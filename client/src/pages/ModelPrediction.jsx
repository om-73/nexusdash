import React, { useState, useEffect, useRef } from 'react';
import { useData } from '../context/DataContext';
import { getModelMetadata, predictModel, downloadModel, predictBatch, downloadBatchResults, explainPrediction } from '../services/api';
import { 
    AlertCircle, CheckCircle, Info, ArrowRight, Zap, Sparkles, 
    UploadCloud, FileSpreadsheet, Download, RefreshCw, BarChart2, 
    ChevronDown, ChevronRight, Sliders, Layers, FileText, Check, HelpCircle
} from 'lucide-react';
import { Link } from 'react-router-dom';

const ModelPrediction = () => {
    const { predictionResult, modelResult } = useData();
    const [metadata, setMetadata] = useState(null);
    const [inputs, setInputs] = useState({});
    const [prediction, setPrediction] = useState(null);
    const [probability, setProbability] = useState(null);
    const [explanation, setExplanation] = useState(null);
    const [explaining, setExplaining] = useState(false);
    const [decisionThreshold, setDecisionThreshold] = useState(0.50);
    const [activeTab, setActiveTab] = useState('single');
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState(null);
    const [predicting, setPredicting] = useState(false);

    // Batch prediction state
    const [batchFile, setBatchFile] = useState(null);
    const [batchFileDetails, setBatchFileDetails] = useState(null);
    const [batchColumns, setBatchColumns] = useState([]);
    const [columnMapping, setColumnMapping] = useState({});
    const [batchScoring, setBatchScoring] = useState(false);
    const [batchProgress, setBatchProgress] = useState(0);
    const [batchResult, setBatchResult] = useState(null);
    const [batchError, setBatchError] = useState(null);
    const [isDragging, setIsDragging] = useState(false);
    const fileInputRef = useRef(null);

    useEffect(() => {
        loadMetadata();
    }, []);

    const loadMetadata = async () => {
        try {
            setLoading(true);
            const data = await getModelMetadata();
            setMetadata(data);

            const initialInputs = {};
            const featureList = data?.features || data?.feature_columns || [];
            featureList.forEach(feature => {
                if (predictionResult?.sample_inputs && predictionResult.sample_inputs[feature] !== undefined) {
                    initialInputs[feature] = predictionResult.sample_inputs[feature];
                } else {
                    initialInputs[feature] = '';
                }
            });
            setInputs(initialInputs);

            if (predictionResult?.prediction !== null && predictionResult?.prediction !== undefined) {
                setPrediction(predictionResult.prediction);
                if (predictionResult.probability !== undefined) {
                    setProbability(predictionResult.probability);
                }
            }
            setError(null);
        } catch (err) {
            console.error(err);
            setError("Failed to load model metadata. Ensure a model is trained via AutoML Studio or the Autonomous Agent.");
        } finally {
            setLoading(false);
        }
    };

    const handleInputChange = (feature, value) => {
        setInputs(prev => ({
            ...prev,
            [feature]: value
        }));
    };

    const handlePredict = async (e) => {
        e.preventDefault();
        setPredicting(true);
        setPrediction(null);
        setProbability(null);
        setExplanation(null);
        setError(null);

        try {
            const formattedInputs = {};
            for (const [key, value] of Object.entries(inputs)) {
                const type = metadata?.feature_types?.[key] || '';
                const isTextType = type === 'text' || type === 'object' || type === 'string' || type === 'category';
                const isTextHeuristic = key.toLowerCase().includes('caption') || key.toLowerCase().includes('text') || key.toLowerCase().includes('description') || key.toLowerCase().includes('message');

                if (isTextType || isTextHeuristic) {
                    formattedInputs[key] = value;
                } else {
                    const num = Number(value);
                    formattedInputs[key] = isNaN(num) ? value : num;
                }
            }

            const result = await predictModel(formattedInputs);
            setPrediction(result.prediction);
            if (result.probability !== undefined) {
                setProbability(result.probability);
            }

            // Trigger SHAP/Attribution explainability
            setExplaining(true);
            try {
                const explainRes = await explainPrediction(formattedInputs);
                setExplanation(explainRes);
            } catch (explainErr) {
                console.warn("[Explainability Notice] SHAP explanation skipped:", explainErr);
            } finally {
                setExplaining(false);
            }

        } catch (err) {
            console.error(err);
            setError(err.response?.data?.error || err.response?.data?.detail || err.message || "Prediction failed");
        } finally {
            setPredicting(false);
        }
    };

    const handleDownload = async () => {
        try {
            const blob = await downloadModel();
            const url = window.URL.createObjectURL(new Blob([blob]));
            const link = document.createElement('a');
            link.href = url;
            link.setAttribute('download', 'model.pkl');
            document.body.appendChild(link);
            link.click();
            link.parentNode.removeChild(link);
        } catch (err) {
            console.error(err);
            setError("Failed to download model");
        }
    };

    // ----------------------------------------------------
    // BATCH PREDICTION HANDLERS
    // ----------------------------------------------------
    const handleFileSelect = (file) => {
        if (!file) return;
        const ext = file.name.substring(file.name.lastIndexOf('.')).toLowerCase();
        if (!['.csv', '.xlsx', '.xls'].includes(ext)) {
            setBatchError("Please select a valid CSV (.csv) or Excel (.xlsx, .xls) file.");
            return;
        }

        setBatchFile(file);
        setBatchFileDetails({
            name: file.name,
            size: (file.size / (1024 * 1024)).toFixed(2) + " MB",
            ext: ext
        });
        setBatchError(null);
        setBatchResult(null);

        // Client-side quick column inspection for CSVs
        if (ext === '.csv') {
            const reader = new FileReader();
            reader.onload = (e) => {
                const text = e.target.result;
                const lines = text.split(/\r?\n/).filter(l => l.trim().length > 0);
                if (lines.length > 0) {
                    const header = lines[0].split(',').map(c => c.trim().replace(/^["']|["']$/g, ''));
                    setBatchColumns(header);
                }
            };
            reader.readAsText(file.slice(0, 15000));
        } else {
            setBatchColumns([]);
        }
    };

    const handleDragOver = (e) => {
        e.preventDefault();
        setIsDragging(true);
    };

    const handleDragLeave = (e) => {
        e.preventDefault();
        setIsDragging(false);
    };

    const handleDrop = (e) => {
        e.preventDefault();
        setIsDragging(false);
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    };

    const handleRunBatchPrediction = async () => {
        if (!batchFile) return;
        setBatchScoring(true);
        setBatchProgress(15);
        setBatchError(null);

        const progressInterval = setInterval(() => {
            setBatchProgress(p => (p < 85 ? p + 10 : p));
        }, 400);

        try {
            const result = await predictBatch(batchFile, columnMapping);
            setBatchProgress(100);
            setTimeout(() => {
                setBatchResult(result);
                setBatchScoring(false);
                clearInterval(progressInterval);
            }, 300);
        } catch (err) {
            clearInterval(progressInterval);
            setBatchScoring(false);
            console.error("Batch prediction error:", err);
            setBatchError(err.response?.data?.error || err.response?.data?.detail || err.message || "Batch prediction failed");
        }
    };

    const handleDownloadScoredCSV = async () => {
        if (!batchResult?.batch_id) return;
        try {
            const blob = await downloadBatchResults(batchResult.batch_id);
            const url = window.URL.createObjectURL(new Blob([blob], { type: 'text/csv' }));
            const link = document.createElement('a');
            link.href = url;
            link.setAttribute('download', `nexusdash_scored_${batchResult.batch_id.slice(0, 8)}.csv`);
            document.body.appendChild(link);
            link.click();
            link.parentNode.removeChild(link);
        } catch (err) {
            console.error("Download scored CSV error:", err);
            setBatchError("Failed to download scored file.");
        }
    };

    const resetBatchState = () => {
        setBatchFile(null);
        setBatchFileDetails(null);
        setBatchColumns([]);
        setColumnMapping({});
        setBatchResult(null);
        setBatchError(null);
        setBatchProgress(0);
    };

    if (loading) return (
        <div className="flex flex-col items-center justify-center p-16 text-slate-500">
            <RefreshCw className="animate-spin text-indigo-600 mb-3" size={32} />
            <p className="font-medium text-sm">Loading Model Inference Engine...</p>
        </div>
    );

    if (error && !metadata) return (
        <div className="container mx-auto p-6 max-w-4xl">
            <div className="p-8 text-center bg-red-50 border border-red-200 rounded-2xl shadow-sm">
                <AlertCircle className="mx-auto text-red-500 mb-3" size={40} />
                <h2 className="text-xl font-bold text-red-900 mb-2">Model Artifacts Missing</h2>
                <p className="text-red-700 text-sm mb-6">{error}</p>
                <div className="flex justify-center gap-3">
                    <Link to="/model" className="px-5 py-2.5 bg-indigo-600 text-white rounded-xl text-sm font-semibold hover:bg-indigo-700 shadow-sm transition">
                        Train in Model Studio
                    </Link>
                    <Link to="/agent" className="px-5 py-2.5 bg-slate-800 text-white rounded-xl text-sm font-semibold hover:bg-slate-700 shadow-sm transition">
                        Launch Autonomous Agent
                    </Link>
                </div>
            </div>
        </div>
    );

    const isClassifier = metadata?.is_classifier || metadata?.problem_type === 'classification';
    const expectedFeatures = metadata?.features || metadata?.feature_columns || [];
    const matchedFeatures = batchColumns.length > 0 ? expectedFeatures.filter(f => batchColumns.includes(f) || columnMapping[f]) : [];
    const missingFeatures = batchColumns.length > 0 ? expectedFeatures.filter(f => !batchColumns.includes(f) && !columnMapping[f]) : [];
    const extraColumns = batchColumns.length > 0 ? batchColumns.filter(c => !expectedFeatures.includes(c)) : [];

    // Decision threshold calculation for binary classification
    const effectivePrediction = (isClassifier && probability !== null && probability !== undefined) 
        ? (probability >= decisionThreshold ? (prediction !== null ? prediction : "Positive") : "Alternative Class")
        : prediction;

    return (
        <div className="container mx-auto p-4 max-w-5xl">
            {/* Header */}
            <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4 mb-6">
                <div>
                    <h1 className="text-3xl font-extrabold bg-gradient-to-r from-blue-600 via-indigo-600 to-purple-600 bg-clip-text text-transparent">
                        Model Inference & Predictions
                    </h1>
                    <p className="text-slate-500 text-xs mt-1">
                        High-velocity single-record scoring with SHAP explainability and industrial-grade batch processing.
                    </p>
                </div>
                <button
                    onClick={handleDownload}
                    className="flex items-center gap-2 bg-slate-900 text-white px-4 py-2 rounded-xl text-xs font-semibold hover:bg-slate-800 shadow-sm transition"
                >
                    <Download size={14} /> Download `.pkl` Model
                </button>
            </div>

            {/* Champion Model Banner */}
            {metadata && (
                <div className="mb-6 bg-gradient-to-r from-emerald-50 via-teal-50 to-cyan-50 border border-emerald-200/80 rounded-2xl p-4 shadow-xs flex items-center justify-between gap-3 flex-wrap">
                    <div className="flex items-center gap-3">
                        <div className="w-10 h-10 rounded-xl bg-emerald-600 text-white flex items-center justify-center shadow-xs">
                            <Zap size={20} />
                        </div>
                        <div>
                            <div className="flex items-center gap-2">
                                <h3 className="text-sm font-bold text-emerald-950">
                                    {metadata.type || metadata.model_type || metadata.model_name || "Champion Model"}
                                </h3>
                                <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-100 text-emerald-800 uppercase tracking-wider">
                                    {isClassifier ? "Classification" : "Regression"}
                                </span>
                            </div>
                            <p className="text-xs text-emerald-700 mt-0.5">
                                Target Variable: <code className="font-bold text-emerald-900 bg-white/60 px-1.5 py-0.5 rounded">{metadata.target || metadata.target_column || "Target"}</code> • Expected Input Dimensions: <strong>{expectedFeatures.length} features</strong>
                            </p>
                        </div>
                    </div>
                    {predictionResult?.timestamp && (
                        <span className="text-[11px] font-mono text-emerald-800 bg-white/90 px-2.5 py-1 rounded-lg border border-emerald-200">
                            Synced {new Date(predictionResult.timestamp).toLocaleTimeString()}
                        </span>
                    )}
                </div>
            )}

            {/* Navigation Tabs */}
            <div className="flex border-b border-slate-200 mb-6 bg-white rounded-t-xl px-4 pt-2 shadow-xs">
                <button
                    className={`py-3 px-5 text-sm font-bold flex items-center gap-2 transition ${activeTab === 'single' ? 'border-b-2 border-indigo-600 text-indigo-600' : 'text-slate-500 hover:text-slate-800'}`}
                    onClick={() => setActiveTab('single')}
                >
                    <Sliders size={16} /> Single Record Prediction
                </button>
                <button
                    className={`py-3 px-5 text-sm font-bold flex items-center gap-2 transition ${activeTab === 'batch' ? 'border-b-2 border-indigo-600 text-indigo-600' : 'text-slate-500 hover:text-slate-800'}`}
                    onClick={() => setActiveTab('batch')}
                >
                    <Layers size={16} /> Batch Prediction Pipeline
                    <span className="px-1.5 py-0.5 text-[10px] font-extrabold bg-indigo-100 text-indigo-700 rounded-full">P0 Real</span>
                </button>
            </div>

            {/* TAB 1: SINGLE PREDICTION */}
            {activeTab === 'single' && (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
                    {/* Left: Input Form */}
                    <div className="lg:col-span-7 bg-white p-6 rounded-2xl border border-slate-200/80 shadow-xs">
                        <div className="flex items-center justify-between mb-4 pb-3 border-b border-slate-100">
                            <h2 className="text-base font-bold text-slate-800 flex items-center gap-2">
                                <Sparkles size={16} className="text-indigo-600" /> Input Feature Vector
                            </h2>
                            <span className="text-xs text-slate-400 font-mono">{expectedFeatures.length} Parameters</span>
                        </div>

                        <form onSubmit={handlePredict} className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                            {expectedFeatures.map(feature => {
                                const type = metadata?.feature_types?.[feature] || '';
                                const isTextType = type === 'text' || type === 'object' || type === 'string' || type === 'category';
                                const isTextHeuristic = /(name|text|desc|msg|message|caption|title|label|category|type|status|group|id)/i.test(feature);
                                const isText = isTextType || isTextHeuristic;
                                const isTextArea = isText && (/(text|desc|caption|message|summary)/i.test(feature));

                                return (
                                    <div key={feature} className={`flex flex-col ${isTextArea ? 'sm:col-span-2' : ''}`}>
                                        <label className="text-xs font-semibold text-slate-700 mb-1.5 capitalize flex items-center justify-between">
                                            <span>{feature.replace(/_/g, ' ')}</span>
                                            <span className="text-[10px] font-mono text-slate-400 font-normal">{isText ? 'text' : 'numeric'}</span>
                                        </label>
                                        {isTextArea ? (
                                            <textarea
                                                className="border border-slate-300 rounded-xl p-2.5 text-xs focus:ring-2 focus:ring-indigo-500 focus:outline-none transition"
                                                value={inputs[feature] || ''}
                                                onChange={(e) => handleInputChange(feature, e.target.value)}
                                                placeholder={`Enter ${feature}...`}
                                                rows="2"
                                                required
                                            />
                                        ) : (
                                            <input
                                                type="text"
                                                className="border border-slate-300 rounded-xl p-2.5 text-xs focus:ring-2 focus:ring-indigo-500 focus:outline-none transition"
                                                value={inputs[feature] !== undefined ? inputs[feature] : ''}
                                                onChange={(e) => handleInputChange(feature, e.target.value)}
                                                placeholder={`Enter ${feature}...`}
                                                required
                                            />
                                        )}
                                    </div>
                                );
                            })}

                            <div className="sm:col-span-2 mt-3 pt-3 border-t border-slate-100">
                                <button
                                    type="submit"
                                    disabled={predicting}
                                    className="w-full bg-gradient-to-r from-blue-600 to-indigo-600 text-white font-bold py-3 rounded-xl hover:shadow-md transition transform hover:-translate-y-0.5 disabled:opacity-50 text-sm flex items-center justify-center gap-2"
                                >
                                    {predicting ? (
                                        <>
                                            <RefreshCw className="animate-spin" size={16} /> Computing Prediction...
                                        </>
                                    ) : (
                                        <>
                                            <Zap size={16} /> Run Model Prediction
                                        </>
                                    )}
                                </button>
                            </div>
                        </form>
                    </div>

                    {/* Right: Results & SHAP Explainability & Threshold */}
                    <div className="lg:col-span-5 space-y-6">
                        {error && (
                            <div className="p-4 bg-red-50 border-l-4 border-red-500 text-red-700 rounded-xl shadow-xs">
                                <p className="font-bold text-xs uppercase tracking-wider mb-1">Inference Error</p>
                                <p className="text-xs">{error}</p>
                            </div>
                        )}

                        {prediction !== null && prediction !== undefined ? (
                            <div className="bg-gradient-to-br from-white to-emerald-50/50 p-6 rounded-2xl border border-emerald-200 shadow-sm relative overflow-hidden">
                                <div className="flex items-center justify-between mb-3">
                                    <div className="flex items-center gap-2">
                                        <div className="w-8 h-8 rounded-lg bg-emerald-600 text-white flex items-center justify-center shadow-xs">
                                            <CheckCircle size={18} />
                                        </div>
                                        <div>
                                            <h3 className="font-bold text-sm text-emerald-950">Prediction Result</h3>
                                            <p className="text-[11px] text-emerald-700">Target: <strong>{metadata?.target || metadata?.target_column || "Target"}</strong></p>
                                        </div>
                                    </div>
                                    {probability !== null && (
                                        <span className="px-2.5 py-1 rounded-full text-xs font-mono font-bold bg-emerald-100 text-emerald-800">
                                            {(probability * 100).toFixed(1)}% Conf.
                                        </span>
                                    )}
                                </div>

                                <div className="mt-4 p-4 bg-white rounded-xl border border-emerald-100 shadow-xs text-center">
                                    <p className="text-3xl font-extrabold text-emerald-700">
                                        {typeof effectivePrediction === 'number' && !Number.isInteger(effectivePrediction)
                                            ? effectivePrediction.toFixed(2)
                                            : String(effectivePrediction)}
                                    </p>
                                </div>

                                {/* Decision Threshold Slider (P10) */}
                                {isClassifier && probability !== null && (
                                    <div className="mt-5 p-3.5 bg-slate-50 rounded-xl border border-slate-200">
                                        <div className="flex justify-between items-center mb-1">
                                            <span className="text-xs font-bold text-slate-700 flex items-center gap-1.5">
                                                <Sliders size={13} className="text-indigo-600" /> Decision Threshold
                                            </span>
                                            <span className="text-xs font-mono font-bold text-indigo-700">
                                                {decisionThreshold.toFixed(2)}
                                            </span>
                                        </div>
                                        <input
                                            type="range"
                                            min="0.10"
                                            max="0.90"
                                            step="0.01"
                                            value={decisionThreshold}
                                            onChange={(e) => setDecisionThreshold(parseFloat(e.target.value))}
                                            className="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-indigo-600"
                                        />
                                        <p className="text-[10px] text-slate-500 mt-2 leading-relaxed">
                                            {decisionThreshold < 0.40 ? (
                                                <span className="text-amber-700 font-medium">⚡ High Sensitivity (Higher Recall): Catches more positive events with higher false positive risk.</span>
                                            ) : decisionThreshold > 0.60 ? (
                                                <span className="text-blue-700 font-medium">🛡️ High Specificity (Higher Precision): Requires stronger model certainty to trigger positive class.</span>
                                            ) : (
                                                <span>Balanced 50/50 decision boundary based on maximum posterior probability.</span>
                                            )}
                                        </p>
                                    </div>
                                )}

                                {/* SHAP Prediction Explainability (P2) */}
                                <div className="mt-6 pt-5 border-t border-emerald-200/60">
                                    <div className="flex items-center justify-between mb-3">
                                        <h4 className="text-xs font-bold text-slate-800 flex items-center gap-1.5">
                                            <HelpCircle size={14} className="text-indigo-600" /> Why This Prediction?
                                        </h4>
                                        <span className="text-[10px] font-mono text-slate-400 bg-white px-2 py-0.5 rounded border border-slate-200">
                                            {explanation?.explainer_method || "SHAP Local Attribution"}
                                        </span>
                                    </div>

                                    {explaining ? (
                                        <div className="flex items-center justify-center p-6 text-slate-400 text-xs gap-2">
                                            <RefreshCw className="animate-spin text-indigo-500" size={14} /> Computing SHAP attribution waterfall...
                                        </div>
                                    ) : explanation?.drivers ? (
                                        <div className="space-y-2">
                                            <div className="text-[11px] text-slate-500 mb-2">
                                                Top feature attributions driving prediction outcome from baseline ({explanation.base_value}):
                                            </div>
                                            {explanation.drivers.slice(0, 5).map((d, i) => {
                                                const isPositive = d.impact === 'positive';
                                                return (
                                                    <div key={i} className="flex items-center justify-between text-xs p-2 rounded-lg bg-white border border-slate-100 shadow-2xs">
                                                        <div className="flex items-center gap-2 overflow-hidden">
                                                            <span className={`w-2 h-2 rounded-full ${isPositive ? 'bg-emerald-500' : 'bg-rose-500'}`} />
                                                            <span className="font-semibold text-slate-800 truncate" title={d.feature}>{d.feature}</span>
                                                            <span className="text-[10px] text-slate-400 font-mono">({d.value})</span>
                                                        </div>
                                                        <span className={`font-mono font-bold text-xs ${isPositive ? 'text-emerald-600' : 'text-rose-600'}`}>
                                                            {isPositive ? `+${d.contribution}` : d.contribution}
                                                        </span>
                                                    </div>
                                                );
                                            })}
                                        </div>
                                    ) : (
                                        <p className="text-xs text-slate-400 italic">Submit inputs to generate local SHAP attribution waterfall.</p>
                                    )}
                                </div>
                            </div>
                        ) : (
                            <div className="bg-slate-50 p-8 rounded-2xl border border-dashed border-slate-300 text-center text-slate-400">
                                <Sparkles size={32} className="mx-auto mb-2 text-slate-300" />
                                <h3 className="font-bold text-sm text-slate-600 mb-1">Ready for Inference</h3>
                                <p className="text-xs max-w-xs mx-auto">Fill in the input feature values on the left and click "Run Model Prediction" to test.</p>
                            </div>
                        )}
                    </div>
                </div>
            )}

            {/* TAB 2: BATCH PREDICTION PIPELINE (P0) */}
            {activeTab === 'batch' && (
                <div className="space-y-6">
                    {/* Upload & Drag-and-drop Card */}
                    {!batchResult && (
                        <div className="bg-white p-6 sm:p-8 rounded-2xl border border-slate-200 shadow-xs">
                            <div className="max-w-2xl mx-auto">
                                <div
                                    onDragOver={handleDragOver}
                                    onDragLeave={handleDragLeave}
                                    onDrop={handleDrop}
                                    onClick={() => fileInputRef.current?.click()}
                                    className={`border-2 border-dashed rounded-2xl p-8 sm:p-12 text-center cursor-pointer transition ${
                                        isDragging ? 'border-indigo-500 bg-indigo-50/50' : 'border-slate-300 hover:border-indigo-400 bg-slate-50/50'
                                    }`}
                                >
                                    <input
                                        type="file"
                                        ref={fileInputRef}
                                        onChange={(e) => handleFileSelect(e.target.files?.[0])}
                                        accept=".csv,.xlsx,.xls"
                                        className="hidden"
                                    />
                                    <div className="w-16 h-16 rounded-2xl bg-indigo-100 text-indigo-600 flex items-center justify-center mx-auto mb-4 shadow-xs">
                                        <UploadCloud size={32} />
                                    </div>
                                    <h3 className="text-base font-bold text-slate-800 mb-1">
                                        Drag & Drop Batch CSV or Excel Dataset
                                    </h3>
                                    <p className="text-xs text-slate-500 mb-4">
                                        Supports <code>.csv</code>, <code>.xlsx</code>, and <code>.xls</code> files up to 50,000+ records.
                                    </p>
                                    <button
                                        type="button"
                                        className="px-4 py-2 bg-white border border-slate-300 rounded-xl text-xs font-bold text-slate-700 hover:bg-slate-50 shadow-2xs"
                                    >
                                        Browse Local Files
                                    </button>
                                </div>

                                {batchError && (
                                    <div className="mt-4 p-4 bg-red-50 border-l-4 border-red-500 text-red-700 rounded-xl text-xs">
                                        <p className="font-bold">Batch Validation Error</p>
                                        <p>{batchError}</p>
                                    </div>
                                )}

                                {/* Selected File & Column Schema Inspector */}
                                {batchFile && (
                                    <div className="mt-6 p-5 bg-slate-50 rounded-2xl border border-slate-200">
                                        <div className="flex items-center justify-between pb-3 border-b border-slate-200">
                                            <div className="flex items-center gap-3">
                                                <FileSpreadsheet className="text-indigo-600" size={24} />
                                                <div>
                                                    <p className="text-xs font-bold text-slate-800">{batchFileDetails?.name}</p>
                                                    <p className="text-[10px] text-slate-500">File size: {batchFileDetails?.size}</p>
                                                </div>
                                            </div>
                                            <button
                                                onClick={resetBatchState}
                                                className="text-xs text-slate-400 hover:text-red-500 transition"
                                            >
                                                Change File
                                            </button>
                                        </div>

                                        {/* Column Schema Matcher */}
                                        {batchColumns.length > 0 && (
                                            <div className="mt-4 space-y-3">
                                                <div className="flex items-center justify-between text-xs">
                                                    <span className="font-bold text-slate-700">Schema Compatibility Audit</span>
                                                    <span className="font-mono text-[11px] text-slate-500">
                                                        Matched: <strong className="text-emerald-600">{matchedFeatures.length}</strong> / {expectedFeatures.length}
                                                    </span>
                                                </div>

                                                {/* Matched Chips */}
                                                <div className="flex flex-wrap gap-1.5">
                                                    {matchedFeatures.map(f => (
                                                        <span key={f} className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[10px] font-semibold bg-emerald-100 text-emerald-800">
                                                            <Check size={10} /> {f}
                                                        </span>
                                                    ))}
                                                </div>

                                                {/* Missing Features Mapping */}
                                                {missingFeatures.length > 0 && (
                                                    <div className="mt-3 p-3 bg-amber-50 rounded-xl border border-amber-200">
                                                        <p className="text-xs font-bold text-amber-900 mb-2 flex items-center gap-1.5">
                                                            <AlertCircle size={14} className="text-amber-600" />
                                                            {missingFeatures.length} Expected Feature(s) Missing in Upload
                                                        </p>
                                                        <p className="text-[11px] text-amber-800 mb-3">
                                                            Select an uploaded column to map to the model's required parameter:
                                                        </p>
                                                        <div className="space-y-2">
                                                            {missingFeatures.map(f => (
                                                                <div key={f} className="flex items-center justify-between gap-3 text-xs">
                                                                    <span className="font-mono text-slate-700 font-semibold">{f}</span>
                                                                    <div className="flex items-center gap-2">
                                                                        <span className="text-[10px] text-slate-400">map to</span>
                                                                        <select
                                                                            value={columnMapping[f] || ''}
                                                                            onChange={(e) => setColumnMapping(prev => ({
                                                                                ...prev,
                                                                                [f]: e.target.value
                                                                            }))}
                                                                            className="border border-slate-300 rounded-lg px-2 py-1 text-xs bg-white text-slate-700 focus:outline-none"
                                                                        >
                                                                            <option value="">-- Choose Uploaded Column --</option>
                                                                            {extraColumns.map(col => (
                                                                                <option key={col} value={col}>{col}</option>
                                                                            ))}
                                                                        </select>
                                                                    </div>
                                                                </div>
                                                            ))}
                                                        </div>
                                                    </div>
                                                )}
                                            </div>
                                        )}

                                        {/* Progress Bar during Batch Scoring */}
                                        {batchScoring && (
                                            <div className="mt-5 space-y-2">
                                                <div className="flex justify-between text-xs font-semibold text-slate-700">
                                                    <span>Running Batch Model Inference...</span>
                                                    <span>{batchProgress}%</span>
                                                </div>
                                                <div className="w-full bg-slate-200 h-2 rounded-full overflow-hidden">
                                                    <div
                                                        className="bg-indigo-600 h-2 rounded-full transition-all duration-300"
                                                        style={{ width: `${batchProgress}%` }}
                                                    />
                                                </div>
                                            </div>
                                        )}

                                        {/* Submit Button */}
                                        <div className="mt-5">
                                            <button
                                                onClick={handleRunBatchPrediction}
                                                disabled={batchScoring}
                                                className="w-full py-3 bg-indigo-600 hover:bg-indigo-700 text-white rounded-xl text-xs font-bold shadow-sm transition disabled:opacity-50 flex items-center justify-center gap-2"
                                            >
                                                {batchScoring ? (
                                                    <>
                                                        <RefreshCw className="animate-spin" size={14} /> Processing Dataset...
                                                    </>
                                                ) : (
                                                    <>
                                                        <Zap size={14} /> Execute Batch Prediction
                                                    </>
                                                )}
                                            </button>
                                        </div>
                                    </div>
                                )}
                            </div>
                        </div>
                    )}

                    {/* Batch Scoring Results View */}
                    {batchResult && (
                        <div className="space-y-6">
                            {/* Summary KPI Banner */}
                            <div className="bg-white p-6 rounded-2xl border border-slate-200 shadow-xs flex flex-wrap items-center justify-between gap-4">
                                <div>
                                    <div className="flex items-center gap-2">
                                        <span className="w-3 h-3 rounded-full bg-emerald-500 animate-pulse" />
                                        <h3 className="text-base font-bold text-slate-900">
                                            Batch Scoring Complete
                                        </h3>
                                    </div>
                                    <p className="text-xs text-slate-500 mt-1">
                                        Processed <strong>{batchResult.total_records.toLocaleString()} records</strong> against Champion Model: <code className="font-semibold text-indigo-700">{batchResult.model_type}</code>
                                    </p>
                                </div>

                                <div className="flex items-center gap-3">
                                    <button
                                        onClick={handleDownloadScoredCSV}
                                        className="px-5 py-2.5 bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl text-xs font-bold shadow-sm transition flex items-center gap-2"
                                    >
                                        <Download size={14} /> Download Scored CSV
                                    </button>
                                    <button
                                        onClick={resetBatchState}
                                        className="px-4 py-2.5 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-xl text-xs font-semibold transition"
                                    >
                                        Score Another File
                                    </button>
                                </div>
                            </div>

                            {/* Class Distribution / Metric Breakdown */}
                            {batchResult.is_classifier && batchResult.class_distribution && (
                                <div className="bg-white p-5 rounded-2xl border border-slate-200 shadow-xs">
                                    <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider mb-3">
                                        Predicted Target Distribution
                                    </h4>
                                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                                        {Object.entries(batchResult.class_distribution).map(([className, dist]) => (
                                            <div key={className} className="p-3 bg-slate-50 rounded-xl border border-slate-100">
                                                <p className="text-[11px] font-semibold text-slate-500 truncate">{className}</p>
                                                <p className="text-lg font-extrabold text-slate-800 mt-1">{dist.count.toLocaleString()}</p>
                                                <p className="text-[10px] font-mono text-indigo-600 font-bold">{dist.percentage}% of total</p>
                                            </div>
                                        ))}
                                    </div>
                                </div>
                            )}

                            {/* Regression Metrics Breakdown */}
                            {!batchResult.is_classifier && batchResult.regression_summary && (
                                <div className="bg-white p-5 rounded-2xl border border-slate-200 shadow-xs">
                                    <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider mb-3">
                                        Prediction Distribution Statistics
                                    </h4>
                                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                                        <div className="p-3 bg-slate-50 rounded-xl border border-slate-100">
                                            <p className="text-[11px] font-semibold text-slate-500">Mean Prediction</p>
                                            <p className="text-lg font-extrabold text-indigo-600 mt-1">{batchResult.regression_summary.mean}</p>
                                        </div>
                                        <div className="p-3 bg-slate-50 rounded-xl border border-slate-100">
                                            <p className="text-[11px] font-semibold text-slate-500">Minimum</p>
                                            <p className="text-lg font-extrabold text-slate-800 mt-1">{batchResult.regression_summary.min}</p>
                                        </div>
                                        <div className="p-3 bg-slate-50 rounded-xl border border-slate-100">
                                            <p className="text-[11px] font-semibold text-slate-500">Maximum</p>
                                            <p className="text-lg font-extrabold text-slate-800 mt-1">{batchResult.regression_summary.max}</p>
                                        </div>
                                        <div className="p-3 bg-slate-50 rounded-xl border border-slate-100">
                                            <p className="text-[11px] font-semibold text-slate-500">Std Deviation</p>
                                            <p className="text-lg font-extrabold text-slate-800 mt-1">{batchResult.regression_summary.std}</p>
                                        </div>
                                    </div>
                                </div>
                            )}

                            {/* Scored Data Preview Table */}
                            {batchResult.preview && batchResult.preview.length > 0 && (
                                <div className="bg-white rounded-2xl border border-slate-200 shadow-xs overflow-hidden">
                                    <div className="p-4 border-b border-slate-200 flex justify-between items-center bg-slate-50">
                                        <h4 className="text-xs font-bold text-slate-800 flex items-center gap-1.5">
                                            <FileText size={14} className="text-indigo-600" /> Scored Records Preview (First 25 Rows)
                                        </h4>
                                        <span className="text-[11px] font-mono text-slate-500">
                                            Total Output Columns: {batchResult.columns?.length}
                                        </span>
                                    </div>
                                    <div className="overflow-x-auto max-h-96">
                                        <table className="w-full text-left text-xs border-collapse">
                                            <thead>
                                                <tr className="bg-slate-100/80 text-slate-700 font-semibold sticky top-0 z-10 border-b border-slate-200">
                                                    <th className="p-2.5 bg-indigo-50 text-indigo-900 border-r border-indigo-100">Prediction</th>
                                                    {batchResult.columns?.includes("Confidence_Score") && (
                                                        <th className="p-2.5 bg-indigo-50/70 text-indigo-900 border-r border-indigo-100">Confidence</th>
                                                    )}
                                                    {batchResult.columns?.filter(c => c !== "Prediction" && c !== "Confidence_Score").map(col => (
                                                        <th key={col} className="p-2.5 whitespace-nowrap">{col}</th>
                                                    ))}
                                                </tr>
                                            </thead>
                                            <tbody className="divide-y divide-slate-100">
                                                {batchResult.preview.map((row, idx) => (
                                                    <tr key={idx} className="hover:bg-slate-50/80 transition font-mono">
                                                        <td className="p-2.5 font-bold text-indigo-600 bg-indigo-50/30 border-r border-indigo-100 whitespace-nowrap">
                                                            {String(row.Prediction)}
                                                        </td>
                                                        {batchResult.columns?.includes("Confidence_Score") && (
                                                            <td className="p-2.5 text-emerald-600 font-bold bg-indigo-50/20 border-r border-indigo-100 whitespace-nowrap">
                                                                {row.Confidence_Score !== undefined ? `${(row.Confidence_Score * 100).toFixed(1)}%` : '-'}
                                                            </td>
                                                        )}
                                                        {batchResult.columns?.filter(c => c !== "Prediction" && c !== "Confidence_Score").map(col => (
                                                            <td key={col} className="p-2.5 whitespace-nowrap text-slate-600">
                                                                {row[col] !== null && row[col] !== undefined ? String(row[col]) : ''}
                                                            </td>
                                                        ))}
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>
                                </div>
                            )}
                        </div>
                    )}
                </div>
            )}
        </div>
    );
};

export default ModelPrediction;
