const express = require('express');
const router = express.Router();
const path = require('path');
const fs = require('fs');
const multer = require('multer');
const dataController = require('../controllers/dataController');
const { authenticate } = require('../middleware/authMiddleware');
const auditLogger = require('../middleware/auditLogger');

const uploadDir = path.join(__dirname, '../uploads');
if (!fs.existsSync(uploadDir)) {
    fs.mkdirSync(uploadDir, { recursive: true });
}
const batchUpload = multer({ dest: uploadDir }).single('file');

// Protect all routes
router.use(authenticate);

router.post('/load', auditLogger('Load Data'), dataController.processUpload);
router.post('/combine', auditLogger('Combine Datasets'), dataController.combineDatasets);
router.get('/state', dataController.getState);
router.post('/clean', auditLogger('Clean Data'), dataController.cleanData);
router.get('/eda', dataController.getEDA);
router.post('/train', auditLogger('Train Model'), dataController.trainModel);
router.get('/export', dataController.exportData);
router.post('/connect', auditLogger('Connect DB'), dataController.connectDatabase);
router.post('/undo', dataController.undoAction);
router.post('/redo', dataController.redoAction);
router.get('/quality', dataController.getDataQuality);
router.get('/pipeline', dataController.getPipeline);
router.get('/eda-summary', dataController.getEDASummary);
router.get('/recommend', dataController.getChartRecommendations);
router.post('/query', dataController.queryMachineLearning);
router.get('/kpi', dataController.getKPIs);
router.post('/kpi/calculate', dataController.calculateKPI);
router.get('/model/download', dataController.downloadModel);
router.get('/model/metadata', dataController.getModelMetadata);
router.post('/predict', dataController.predictModel);
router.post('/model/predict_batch', batchUpload, dataController.predictBatch);
router.get('/model/download_batch/:id', dataController.downloadBatch);
router.post('/model/explain', dataController.explainPrediction);

// Observability & Contracts
router.post('/register', dataController.registerDataset);
router.get('/health/:id', dataController.checkHealth);
router.post('/contracts', dataController.saveContract);
router.post('/validate-contract', dataController.validateContract);

// Compliance (PII)
router.get('/scan-pii', dataController.scanPII);
router.post('/mask-data', auditLogger('Mask Data'), dataController.maskData);

const agentController = require('../controllers/agentController');

// Intelligence & AI
router.post('/ai/chat', dataController.aiChat);
router.post('/ai/configure', dataController.configureAI);
router.post('/analyze-drivers', dataController.analyzeDrivers);
router.post('/agent/run', auditLogger('Autonomous Agent Run'), agentController.runAgent);
router.post('/agent/sample', auditLogger('Load Agent Sample'), agentController.loadSample);
router.post('/agent/plan', agentController.getPlan);


// Analytics & Engineering
router.post('/query/builder', dataController.queryBuilder);
router.post('/features/register', dataController.registerFeature);
router.get('/features', dataController.getFeatures);
router.post('/feature/engineer', auditLogger('Feature Engineering'), dataController.engineerFeature);
router.post('/notebook', dataController.executeNotebook);

// Time Travel & History
router.get('/history/snapshots/:id', dataController.getSnapshotHistory);
router.post('/history/revert', dataController.revertToSnapshot);
router.post('/history/diff', dataController.diffSnapshots);

// Custom Dashboards
router.post('/dashboards/save', dataController.saveDashboard);
router.get('/dashboards', dataController.listDashboards);
router.get('/dashboards/:id', dataController.getDashboard);

// Asynchronous Job Processing & Real-Time Streaming (P5)
router.post('/jobs/submit', dataController.submitJob);
router.get('/jobs/:id/status', dataController.getJobStatus);
router.get('/jobs/:id/stream', dataController.streamJob);

// Large Dataset Processing (P6) & Data Drift Detection (P7)
router.post('/query/sql', dataController.executeSqlQuery);
router.get('/drift', dataController.getDataDrift);

// Visual Database Schema Explorer (P8)
router.post('/db/introspect', dataController.introspectDatabase);
router.post('/db/preview_table', dataController.previewTable);

module.exports = router;
