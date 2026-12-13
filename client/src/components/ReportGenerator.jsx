import React, { useState } from 'react';
import { Download, Loader, FileText, Check } from 'lucide-react';

export default function ReportGenerator({ targetId = 'root', fileName = 'nexusdash_executive_report.pdf' }) {
    const [loading, setLoading] = useState(false);
    const [downloaded, setDownloaded] = useState(false);

    const handleExport = async () => {
        const input = document.getElementById(targetId);
        if (!input) {
            alert(`Report element #${targetId} not found.`);
            return;
        }

        setLoading(true);
        setDownloaded(false);
        try {
            const [jspdfModule, { toPng }] = await Promise.all([
                import('jspdf'),
                import('html-to-image')
            ]);
            const jsPDF = jspdfModule.jsPDF || jspdfModule.default?.jsPDF || jspdfModule.default;

            // High-resolution capture
            const imgData = await toPng(input, {
                cacheBust: true,
                pixelRatio: 2,
                backgroundColor: '#ffffff'
            });

            const pdf = new jsPDF('p', 'mm', 'a4');
            const pdfWidth = pdf.internal.pageSize.getWidth();
            const pdfHeight = pdf.internal.pageSize.getHeight();

            const imgProperties = pdf.getImageProperties(imgData);
            const imgWidth = pdfWidth - 20; // 10mm margins on left and right
            const imgHeight = (imgProperties.height * imgWidth) / imgProperties.width;

            const contentPageHeight = pdfHeight - 24; // Margin for header & footer
            let heightLeft = imgHeight;
            let position = 14; // Start below header

            // Add first page content
            pdf.addImage(imgData, 'PNG', 10, position, imgWidth, imgHeight, undefined, 'FAST');
            heightLeft -= contentPageHeight;

            // Handle multi-page content cleanly
            while (heightLeft > 0) {
                position = position - contentPageHeight;
                pdf.addPage();
                pdf.addImage(imgData, 'PNG', 10, position, imgWidth, imgHeight, undefined, 'FAST');
                heightLeft -= contentPageHeight;
            }

            // Stamp Executive Headers & Footers on every page
            const totalPages = pdf.internal.getNumberOfPages();
            for (let i = 1; i <= totalPages; i++) {
                pdf.setPage(i);

                // Top Header Line
                pdf.setDrawColor(226, 232, 240);
                pdf.setLineWidth(0.3);
                pdf.line(10, 10, pdfWidth - 10, 10);

                pdf.setFontSize(7.5);
                pdf.setTextColor(71, 85, 105);
                pdf.text("NEXUSDASH PLATFORM • EXECUTIVE INTELLIGENCE REPORT", 10, 8);
                pdf.text(new Date().toLocaleDateString(), pdfWidth - 28, 8);

                // Bottom Footer Line
                pdf.line(10, pdfHeight - 10, pdfWidth - 10, pdfHeight - 10);
                pdf.setFontSize(7);
                pdf.setTextColor(148, 163, 184);
                pdf.text("CONFIDENTIAL • 100% OPEN-SOURCE AUTOML ENGINE", 10, pdfHeight - 6);
                pdf.text(`Page ${i} of ${totalPages}`, pdfWidth - 24, pdfHeight - 6);
            }

            pdf.save(fileName.endsWith('.pdf') ? fileName : `${fileName}.pdf`);
            setDownloaded(true);
            setTimeout(() => setDownloaded(false), 3000);
        } catch (error) {
            console.error('Report Generation Error:', error);
            alert('Failed to generate PDF. Make sure all visuals are rendered.');
        } finally {
            setLoading(false);
        }
    };

    return (
        <button
            onClick={handleExport}
            disabled={loading}
            className="flex items-center gap-2 px-3.5 py-2 bg-slate-900 text-white rounded-xl text-xs font-semibold hover:bg-slate-800 transition-colors shadow-xs disabled:opacity-50"
        >
            {loading ? (
                <>
                    <Loader size={14} className="animate-spin text-indigo-400" /> Generating Executive PDF...
                </>
            ) : downloaded ? (
                <>
                    <Check size={14} className="text-emerald-400" /> PDF Downloaded
                </>
            ) : (
                <>
                    <FileText size={14} /> Export Executive PDF
                </>
            )}
        </button>
    );
}
