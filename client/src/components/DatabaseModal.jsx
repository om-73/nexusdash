import React, { useState } from 'react';
import { 
    X, Database, Table, Columns, Play, RefreshCw, Key, 
    Layers, ChevronRight, ChevronDown, CheckCircle, AlertCircle, FileSpreadsheet, Zap
} from 'lucide-react';
import { introspectDatabase, previewDatabaseTable, connectDatabase } from '../services/api';
import { useNavigate } from 'react-router-dom';

export default function DatabaseModal({ isOpen, onClose, onConnected }) {
    const navigate = useNavigate();
    const [dbType, setDbType] = useState('sqlite');
    const [connString, setConnString] = useState('');
    const [query, setQuery] = useState('SELECT * FROM users LIMIT 100;');
    const [collection, setCollection] = useState('users');
    const [loading, setLoading] = useState(false);
    const [introspecting, setIntrospecting] = useState(false);
    const [schema, setSchema] = useState(null);
    const [expandedTables, setExpandedTables] = useState({});
    const [selectedTable, setSelectedTable] = useState(null);
    const [previewData, setPreviewData] = useState(null);
    const [error, setError] = useState(null);

    if (!isOpen) return null;

    const handleIntrospect = async () => {
        setIntrospecting(true);
        setError(null);
        try {
            const data = await introspectDatabase({
                db_type: dbType,
                connection_string: connString
            });
            setSchema(data);
            if (data.tables && data.tables.length > 0) {
                const firstTable = data.tables[0].name;
                setSelectedTable(firstTable);
                setQuery(`SELECT * FROM ${firstTable} LIMIT 1000;`);
                setExpandedTables({ [firstTable]: true });
                handleTablePreview(firstTable, data.connection_string);
            }
        } catch (err) {
            console.error('Introspection error:', err);
            setError(err.response?.data?.error || err.response?.data?.detail || err.message || 'Failed to inspect database');
        } finally {
            setIntrospecting(false);
        }
    };

    const handleTablePreview = async (tableName, activeConn) => {
        setSelectedTable(tableName);
        setQuery(`SELECT * FROM ${tableName} LIMIT 1000;`);
        try {
            const res = await previewDatabaseTable({
                connection_string: activeConn || connString || schema?.connection_string,
                table_name: tableName,
                limit: 15
            });
            setPreviewData(res);
        } catch (err) {
            console.warn('Table preview skipped:', err);
        }
    };

    const toggleTableExpand = (tableName) => {
        setExpandedTables(prev => ({
            ...prev,
            [tableName]: !prev[tableName]
        }));
    };

    const handleConnectAndLoad = async () => {
        setLoading(true);
        setError(null);
        try {
            const payload = {
                db_type: dbType,
                connection_string: connString || schema?.connection_string,
                query: query,
                collection: dbType === 'mongodb' ? collection : undefined
            };

            const dataRes = await connectDatabase(payload);
            if (onConnected) {
                onConnected(dataRes, payload);
            }
            onClose();
            navigate('/dashboard/custom');
        } catch (err) {
            console.error('Connection error:', err);
            setError(err.response?.data?.error || err.response?.data?.detail || err.message || 'Failed to load table into session');
        } finally {
            setLoading(false);
        }
    };

    const handleUseBuiltInSqlite = () => {
        setDbType('sqlite');
        setConnString('');
        handleIntrospect();
    };

    return (
        <div className="fixed inset-0 bg-black/60 z-50 flex items-center justify-center backdrop-blur-xs p-4 animate-fade-in">
            <div className="bg-white rounded-2xl w-full max-w-5xl shadow-2xl overflow-hidden flex flex-col max-h-[92vh]">
                {/* Header */}
                <div className="px-6 py-4 border-b border-slate-100 flex justify-between items-center bg-slate-50">
                    <div className="flex items-center gap-2.5">
                        <div className="w-8 h-8 rounded-lg bg-indigo-600 text-white flex items-center justify-center shadow-xs">
                            <Database size={16} />
                        </div>
                        <div>
                            <h3 className="text-base font-bold text-slate-900">
                                Visual Database Schema Explorer
                            </h3>
                            <p className="text-xs text-slate-500">
                                Connect live databases, explore tables and columns, and load parameterized queries into NexusDash.
                            </p>
                        </div>
                    </div>
                    <button onClick={onClose} className="text-slate-400 hover:text-slate-600 p-1.5 rounded-lg hover:bg-slate-200 transition">
                        <X size={20} />
                    </button>
                </div>

                {/* Connection Controls Bar */}
                <div className="p-4 bg-slate-50/70 border-b border-slate-200 flex flex-wrap items-center gap-3">
                    <div className="w-36">
                        <select
                            value={dbType}
                            onChange={e => setDbType(e.target.value)}
                            className="w-full text-xs font-semibold p-2 bg-white border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-indigo-500"
                        >
                            <option value="sqlite">SQLite (Free Local)</option>
                            <option value="postgresql">PostgreSQL</option>
                            <option value="mysql">MySQL</option>
                            <option value="mongodb">MongoDB</option>
                        </select>
                    </div>

                    <div className="flex-1 min-w-[200px]">
                        <input
                            type="text"
                            value={connString}
                            onChange={e => setConnString(e.target.value)}
                            placeholder={dbType === 'sqlite' ? "Leave blank to explore built-in users.db / metadata.db" : "postgresql://user:password@localhost:5432/dbname"}
                            className="w-full text-xs p-2 bg-white border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-indigo-500 font-mono"
                        />
                    </div>

                    <button
                        onClick={handleIntrospect}
                        disabled={introspecting}
                        className="px-4 py-2 bg-indigo-600 hover:bg-indigo-700 text-white rounded-xl text-xs font-bold shadow-xs transition flex items-center gap-1.5 disabled:opacity-50"
                    >
                        {introspecting ? <RefreshCw className="animate-spin" size={13} /> : <Zap size={13} />}
                        Introspect Schema
                    </button>

                    <button
                        onClick={handleUseBuiltInSqlite}
                        type="button"
                        className="px-3 py-2 bg-white border border-slate-300 text-slate-700 hover:bg-slate-100 rounded-xl text-xs font-semibold shadow-2xs transition"
                    >
                        Local SQLite Demo
                    </button>
                </div>

                {error && (
                    <div className="p-3 mx-4 mt-3 bg-red-50 border-l-4 border-red-500 text-red-700 rounded-lg text-xs">
                        <p className="font-bold">Database Error</p>
                        <p>{error}</p>
                    </div>
                )}

                {/* Main Explorer Body */}
                <div className="flex-1 grid grid-cols-1 md:grid-cols-12 overflow-hidden divide-y md:divide-y-0 md:divide-x divide-slate-200">
                    {/* Left: Schema Tree View */}
                    <div className="md:col-span-4 p-4 overflow-y-auto bg-slate-50/50 space-y-3">
                        <div className="flex items-center justify-between text-xs font-bold text-slate-700 uppercase tracking-wider pb-2 border-b border-slate-200">
                            <span>Tables & Schemas</span>
                            <span className="font-mono text-[10px] text-slate-400 font-normal">
                                {schema?.tables?.length || 0} Tables Found
                            </span>
                        </div>

                        {introspecting ? (
                            <div className="p-8 text-center text-xs text-slate-400">
                                <RefreshCw className="animate-spin text-indigo-500 mx-auto mb-2" size={18} />
                                Introspecting catalog...
                            </div>
                        ) : schema?.tables && schema.tables.length > 0 ? (
                            <div className="space-y-1.5">
                                {schema.tables.map(tbl => {
                                    const isExpanded = expandedTables[tbl.name];
                                    const isSelected = selectedTable === tbl.name;

                                    return (
                                        <div key={tbl.name} className="rounded-xl border border-slate-200 bg-white overflow-hidden shadow-2xs">
                                            <div
                                                onClick={() => {
                                                    toggleTableExpand(tbl.name);
                                                    handleTablePreview(tbl.name);
                                                }}
                                                className={`p-2.5 flex items-center justify-between cursor-pointer transition ${
                                                    isSelected ? 'bg-indigo-50/70 border-l-3 border-indigo-600' : 'hover:bg-slate-50'
                                                }`}
                                            >
                                                <div className="flex items-center gap-2 overflow-hidden">
                                                    {isExpanded ? <ChevronDown size={14} className="text-slate-400 flex-shrink-0" /> : <ChevronRight size={14} className="text-slate-400 flex-shrink-0" />}
                                                    <Table size={14} className="text-indigo-600 flex-shrink-0" />
                                                    <span className="text-xs font-bold text-slate-800 truncate">{tbl.name}</span>
                                                </div>
                                                <span className="text-[10px] font-mono text-slate-400 bg-slate-100 px-1.5 py-0.5 rounded">
                                                    {tbl.row_count} rows
                                                </span>
                                            </div>

                                            {/* Columns List */}
                                            {isExpanded && tbl.columns && (
                                                <div className="px-3 pb-2 pt-1 border-t border-slate-100 space-y-1 bg-slate-50/40">
                                                    {tbl.columns.map(col => (
                                                        <div key={col.name} className="flex items-center justify-between text-[11px] py-1 text-slate-600 font-mono">
                                                            <div className="flex items-center gap-1.5 overflow-hidden">
                                                                {col.primary_key ? (
                                                                    <Key size={11} className="text-amber-500 flex-shrink-0" title="Primary Key" />
                                                                ) : (
                                                                    <Columns size={11} className="text-slate-400 flex-shrink-0" />
                                                                )}
                                                                <span className="truncate">{col.name}</span>
                                                            </div>
                                                            <span className="text-[10px] text-slate-400">{col.type}</span>
                                                        </div>
                                                    ))}
                                                </div>
                                            )}
                                        </div>
                                    );
                                })}
                            </div>
                        ) : (
                            <div className="p-8 text-center text-xs text-slate-400">
                                <Database size={24} className="mx-auto text-slate-300 mb-2" />
                                Click "Introspect Schema" to visualize database architecture.
                            </div>
                        )}
                    </div>

                    {/* Right: Query Editor & Data Preview */}
                    <div className="md:col-span-8 p-4 flex flex-col overflow-y-auto space-y-4">
                        {/* SQL Query Editor */}
                        <div className="space-y-1.5">
                            <div className="flex items-center justify-between text-xs">
                                <label className="font-bold text-slate-700 flex items-center gap-1.5">
                                    <Play size={13} className="text-indigo-600" /> SQL Parameterized Query
                                </label>
                                <span className="text-[10px] text-slate-400 font-mono">Auto-limits output for safety</span>
                            </div>
                            <textarea
                                value={query}
                                onChange={e => setQuery(e.target.value)}
                                rows={3}
                                className="w-full text-xs font-mono p-3 bg-slate-900 text-indigo-200 rounded-xl focus:outline-none focus:ring-2 focus:ring-indigo-500 border border-slate-800"
                                placeholder="SELECT * FROM table WHERE condition LIMIT 1000"
                            />
                        </div>

                        {/* Quick Data Preview Table */}
                        <div className="flex-1 flex flex-col min-h-[220px]">
                            <div className="flex items-center justify-between mb-2">
                                <span className="text-xs font-bold text-slate-700 flex items-center gap-1.5">
                                    <FileSpreadsheet size={13} className="text-slate-500" />
                                    {selectedTable ? `Table Preview: ${selectedTable}` : 'Data Preview'}
                                </span>
                                {previewData?.total_rows && (
                                    <span className="text-[11px] font-mono text-emerald-600 font-bold">
                                        Showing {previewData.preview?.length} of {previewData.total_rows} sample records
                                    </span>
                                )}
                            </div>

                            {previewData?.preview && previewData.preview.length > 0 ? (
                                <div className="border border-slate-200 rounded-xl overflow-x-auto max-h-56">
                                    <table className="w-full text-left text-xs border-collapse">
                                        <thead>
                                            <tr className="bg-slate-100 text-slate-700 font-semibold sticky top-0 border-b border-slate-200">
                                                {previewData.columns?.map(col => (
                                                    <th key={col} className="p-2 whitespace-nowrap text-[11px]">{col}</th>
                                                ))}
                                            </tr>
                                        </thead>
                                        <tbody className="divide-y divide-slate-100">
                                            {previewData.preview.map((row, idx) => (
                                                <tr key={idx} className="hover:bg-slate-50 font-mono text-[11px]">
                                                    {previewData.columns?.map(col => (
                                                        <td key={col} className="p-2 whitespace-nowrap text-slate-600">
                                                            {row[col] !== null && row[col] !== undefined ? String(row[col]) : ''}
                                                        </td>
                                                    ))}
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>
                                </div>
                            ) : (
                                <div className="flex-1 flex items-center justify-center p-8 bg-slate-50 rounded-xl border border-dashed border-slate-200 text-slate-400 text-xs">
                                    Select a table on the left to preview schema and records.
                                </div>
                            )}
                        </div>
                    </div>
                </div>

                {/* Footer Action Buttons */}
                <div className="p-4 border-t border-slate-200 bg-slate-50 flex items-center justify-between">
                    <span className="text-xs text-slate-500">
                        {selectedTable ? `Selected: ${selectedTable}` : 'Select a table or write custom SQL'}
                    </span>
                    <div className="flex items-center gap-2">
                        <button
                            onClick={onClose}
                            className="px-4 py-2 text-slate-600 font-semibold hover:bg-slate-200 rounded-xl text-xs transition"
                        >
                            Cancel
                        </button>
                        <button
                            onClick={handleConnectAndLoad}
                            disabled={loading || !query.trim()}
                            className="px-5 py-2.5 bg-indigo-600 hover:bg-indigo-700 text-white rounded-xl text-xs font-bold shadow-sm transition flex items-center gap-2 disabled:opacity-50"
                        >
                            {loading ? (
                                <>
                                    <RefreshCw className="animate-spin" size={14} /> Loading Table...
                                </>
                            ) : (
                                <>
                                    <CheckCircle size={14} /> Load Table into NexusDash
                                </>
                            )}
                        </button>
                    </div>
                </div>
            </div>
        </div>
    );
}
