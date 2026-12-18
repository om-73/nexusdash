const express = require('express');
const cors = require('cors');
const dotenv = require('dotenv');
const path = require('path');
const fs = require('fs');
const compression = require('compression');

dotenv.config({ path: path.join(__dirname, '.env') });

const app = express();
const PORT = process.env.PORT || 5001;

// Middleware
app.use(cors());
app.use(compression());
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true, limit: '50mb' }));

// Request Logger
app.use((req, res, next) => {
    console.log(`${new Date().toISOString()} - ${req.method} ${req.url}`);
    next();
});

const { setupCleanupSchedule } = require('./utils/fileCleanup');

// Uploads directory
const uploadDir = path.join(__dirname, 'uploads');
if (!fs.existsSync(uploadDir)) {
    fs.mkdirSync(uploadDir);
}
app.use('/uploads', express.static(uploadDir));

// Initialize Auto-Cleanup
setupCleanupSchedule(uploadDir);

// Initialize Auth (Seed default user)
const { initializeDefaultUser } = require('./utils/authUtils');
initializeDefaultUser();

// Routes
app.use('/api/auth', require('./routes/authRoutes'));
app.use('/api/upload', require('./routes/uploadRoutes'));
app.use('/api/data', require('./routes/dataRoutes'));
app.use('/api/agent', require('./routes/agentRoutes'));

// python process management
let recentLogs = "Not started (SPAWN_PYTHON != true)";

if (process.env.SPAWN_PYTHON === 'true') {
    const { spawn } = require('child_process');

    // Logs buffer
    recentLogs = "Initializing...";

    // Start Python Engine Programmatically
    const pythonCwd = path.join(__dirname, '../data_engine');
    const localVenvPython = path.join(pythonCwd, 'venv/bin/python');
    // Prefer data_engine/venv/bin/python if it exists, otherwise fall back to PYTHON_PATH or 'python'
    const pythonCmd = fs.existsSync(localVenvPython)
        ? localVenvPython
        : (process.env.PYTHON_PATH || 'python');
    const pythonProcess = spawn(pythonCmd, ['-m', 'uvicorn', 'app.main:app', '--host', '0.0.0.0', '--port', '8000'], {
        cwd: pythonCwd,
        env: { ...process.env, PYTHONUNBUFFERED: '1' }
    });

    console.log('[Orchestrator] Spawning Python Engine...');

    pythonProcess.on('error', (err) => {
        const msg = `\n[FATAL] Failed to spawn Python process: ${err.message}. (Is 'python' command available?)`;
        console.error(msg);
        recentLogs += msg;
    });

    pythonProcess.stdout.on('data', (data) => {
        const chunk = data.toString();
        console.log('[Python]', chunk);
        recentLogs += chunk;
        if (recentLogs.length > 5000) recentLogs = recentLogs.slice(-5000);
    });

    pythonProcess.stderr.on('data', (data) => {
        const chunk = data.toString();
        console.error('[Python ERR]', chunk);
        recentLogs += chunk;
        if (recentLogs.length > 5000) recentLogs = recentLogs.slice(-5000);
    });

    pythonProcess.on('close', (code) => {
        const msg = `\n[FATAL] Python process exited with code ${code}`;
        console.error(msg);
        recentLogs += msg;
    });
}

// Lightweight keep-warm ping (responds immediately without blocking on Python)
app.get('/api/ping', (req, res) => {
    res.status(200).json({ ok: true, service: 'nexusdash-gateway', timestamp: Date.now() });
});

// Logs API
app.get('/api/health', async (req, res) => {
    try {
        const pythonUrl = process.env.PYTHON_ENGINE_URL || 'http://127.0.0.1:8000';
        const axios = require('axios');
        console.log(`[Health] Checking Python engine at: ${pythonUrl}`);
        const pythonRes = await axios.get(`${pythonUrl}/`, { timeout: 10000 });
        res.json({
            status: 'healthy',
            server: 'online',
            python: pythonRes.status === 200 ? 'connected' : 'error',
            python_url: pythonUrl
        });
    } catch (error) {
        console.error('[Health Check Error]:', error.message);
        // Debug Frontend Path
        const clientDir = path.join(__dirname, '../client');
        let clientFiles = [];
        try {
            if (fs.existsSync(clientDir)) {
                clientFiles = fs.readdirSync(clientDir);
                const distPath = path.join(clientDir, 'dist');
                if (fs.existsSync(distPath)) {
                    clientFiles.push('dist_contents: ' + fs.readdirSync(distPath).join(', '));
                } else {
                    clientFiles.push('NO DIST FOLDER');
                }
            } else {
                clientFiles.push('NO CLIENT FOLDER');
            }
        } catch (e) {
            clientFiles.push('Error reading client dir: ' + e.message);
        }

        res.status(200).json({
            status: 'degraded',
            server: 'online',
            python: 'disconnected',
            error_code: error.code,
            details: error.message,
            recent_logs: recentLogs,
            client_debug: clientFiles
        });
    }
});

// Debug Endpoint for Logs
app.get('/api/debug/logs', (req, res) => {
    res.json({
        recent_logs: recentLogs,
        timestamp: new Date().toISOString(),
        env: {
            NODE_ENV: process.env.NODE_ENV,
            SPAWN_PYTHON: process.env.SPAWN_PYTHON,
            PYTHON_URL: process.env.PYTHON_ENGINE_URL || 'http://127.0.0.1:8000'
        }
    });
});

app.post('/api/cleanup', async (req, res) => {
    try {
        console.log('[Manual Cleanup] Cleanup requested via API');
        const uploadDirPath = path.join(__dirname, 'uploads');
        const fsp = require('fs').promises;

        if (!fs.existsSync(uploadDirPath)) {
            return res.json({ message: 'Upload directory does not exist', deletedCount: 0, deletedFiles: [], freedSpaceMB: '0.00' });
        }

        const files = await fsp.readdir(uploadDirPath);
        const now = Date.now();
        const FILE_RETENTION_TIME = process.env.FILE_RETENTION_HOURS ?
            (parseInt(process.env.FILE_RETENTION_HOURS) * 60 * 60 * 1000) :
            (24 * 60 * 60 * 1000);

        let deletedFiles = [];
        let totalSize = 0;

        for (const file of files) {
            if (file === '.gitkeep') continue;

            const filePath = path.join(uploadDirPath, file);
            try {
                const stats = await fsp.stat(filePath);
                const age = now - stats.mtimeMs;
                if (age > FILE_RETENTION_TIME) {
                    await fsp.unlink(filePath);
                    console.log(`[Manual Cleanup] Deleted: ${file}`);
                    deletedFiles.push(file);
                    totalSize += stats.size;
                }
            } catch (err) {
                console.error(`[Manual Cleanup] Error processing file ${file}:`, err.message);
            }
        }

        res.json({
            message: 'Cleanup completed',
            deletedCount: deletedFiles.length,
            deletedFiles: deletedFiles,
            freedSpaceMB: (totalSize / (1024 * 1024)).toFixed(2)
        });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Serve static files from the React client with optimized caching headers
const clientDistPaths = [
    path.join(__dirname, '../client/dist'),
    path.join(__dirname, '../dist')
];

const staticOptions = {
    maxAge: '1d',
    setHeaders: (res, filePath) => {
        if (filePath.includes(path.sep + 'assets' + path.sep)) {
            // Hashed Vite chunks and assets are immutable - browser can load them in 0ms from disk cache
            res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
        } else if (filePath.endsWith('.html')) {
            // HTML should revalidate
            res.setHeader('Cache-Control', 'public, max-age=0, must-revalidate');
        }
    }
};

clientDistPaths.forEach((distPath) => {
    app.use(express.static(distPath, staticOptions));
});

// Handle React routing, return all requests to React app
app.get(/(.*)/, (req, res) => {
    const indexPaths = clientDistPaths.map((distPath) => path.join(distPath, 'index.html'));
    const indexPath = indexPaths.find((candidate) => fs.existsSync(candidate));
    if (indexPath) {
        return res.sendFile(indexPath);
    } else {
        const searchedPaths = indexPaths.join(', ');
        console.error(`Frontend build not found. Searched: ${searchedPaths}`);
        res.status(500).send(`
            <html>
                <body style="font-family: sans-serif; text-align: center; padding: 50px;">
                    <h1 style="color: #e11d48;">Deployment Error: Frontend Not Found</h1>
                    <p>The backend is running, but the frontend build files are missing.</p>
                    <p><strong>Debugging Tips for Render:</strong></p>
                    <ul style="text-align: left; display: inline-block;">
                        <li>Ensure your <strong>Build Command</strong> is set to: <code>npm run build</code></li>
                        <li>Check if the build logs show "vite build" output.</li>
                        <li>Paths checked: ${searchedPaths}</li>
                    </ul>
                </body>
            </html>
        `);
    }
});

// Error Handler
app.use((err, req, res, next) => {
    console.error(`[Fatal Error] ${req.method} ${req.url}:`, err.message);
    console.error(err.stack);
    res.status(500).json({
        error: 'Internal Server Error',
        message: err.message,
        path: req.url
    });
});

app.listen(PORT, () => {
    console.log(`Server running on port ${PORT}`);
});
