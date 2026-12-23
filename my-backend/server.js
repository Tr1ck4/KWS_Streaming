// server.js
const express = require('express');
const http = require('http');
const WebSocket = require('ws');
const cors = require('cors');
const multer = require('multer');
const path = require('path');
const fs = require('fs');

const app = express();
const wss = new WebSocket.Server({ port:8000 });
const PORT = 3000;

app.use(cors());
app.use(express.json());
app.use(express.static('public')); // Put index.html in /public

// Create upload directory if it doesn't exist
const uploadDir = './uploads';
const FILES_DIR = path.join(__dirname, 'uploads'); 
const metadataPath = path.join(__dirname, 'uploads', 'metadata.json');

if (!fs.existsSync(uploadDir)) {
  fs.mkdirSync(uploadDir);
}

// Configure multer
const storage = multer.diskStorage({
  destination: function (req, file, cb) {
    cb(null, uploadDir);
  },
  filename: function (req, file, cb) {
    cb(null, file.originalname);
  }
});
const upload = multer({ storage: storage });


// Routes
app.get('/', (req, res) => {
  res.json({ message: 'Welcome to the Node.js backend with file upload!' });
});

// File upload route
app.post('/upload', upload.single('model'), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ message: 'No file uploaded.' });
  }

  const version = req.body.version || Date.now().toString(); // fallback to timestamp if version not provided

  let labels = [];
  if (req.body.labels) {
    try {
      if (typeof req.body.labels === 'string') {
        labels = JSON.parse(req.body.labels); // parse JSON string if needed
      } else if (Array.isArray(req.body.labels)) {
        labels = req.body.labels;
      }
    } catch (err) {
      console.warn('Failed to parse labels:', err);
      labels = [];
    }
  }

  // Save metadata to JSON file
  const metadata = {
    version: version,
    filename: req.file.filename,
    uploadedAt: new Date().toISOString()
  };

  const metadataPath = path.join(uploadDir, 'metadata.json');
  fs.writeFileSync(metadataPath, JSON.stringify(metadata, null, 2));

  const labelsPath = path.join(uploadDir, 'labels.json');
  fs.writeFileSync(labelsPath, JSON.stringify(labels, null, 2));

  res.json({
    message: 'File uploaded successfully!',
    filename: req.file.filename,
    path: req.file.path,
    version: version,
    labels: labels
  });
});

// GET /update - Serve the latest .bin file based on metadata
app.get('/update', (req, res) => {
  const metadataPath = path.join(uploadDir, 'metadata.json');

  // Check if metadata exists
  if (!fs.existsSync(metadataPath)) {
    return res.status(404).json({ message: 'No firmware metadata found.' });
  }

  // Read and parse metadata
  const metadata = JSON.parse(fs.readFileSync(metadataPath, 'utf8'));
  const filePath = path.join(uploadDir, metadata.filename);
  const stats = fs.statSync(filePath);

  // Check if the .bin file exists
  if (!fs.existsSync(filePath)) {
    return res.status(404).json({ message: 'Firmware binary not found.' });
  }

  // Set headers for download
  res.setHeader('Content-Type', 'application/octet-stream');
  res.setHeader('Content-Disposition', `attachment; filename="${metadata.filename}"`);
  res.setHeader('Content-Length', stats.size);

  // Stream the file
  const fileStream = fs.createReadStream(filePath);
  fileStream.pipe(res);
});


app.get('/labels', (req, res) => {
  const labelsPath = path.join(uploadDir, 'labels.json');

  if (!fs.existsSync(labelsPath)) {
    return res.status(404).json({ error: 'Labels not found' });
  }

  fs.readFile(labelsPath, 'utf-8', (err, data) => {
    if (err) {
      return res.status(500).json({ error: 'Failed to read labels file' });
    }

    try {
      const labels = JSON.parse(data);
      res.json(labels);
    } catch (parseErr) {
      res.status(500).json({ error: 'Failed to parse labels file' });
    }
  });
});

app.get('/files', (req, res) => {
  fs.readdir(FILES_DIR, (err, files) => {
    if (err) {
      console.error('Failed to read directory:', err);
      return res.status(500).json({ error: 'Failed to list files' });
    }

    // Optionally, filter only files (exclude folders)
    const fileList = files.filter(file => {
      const filePath = path.join(FILES_DIR, file);
      return fs.statSync(filePath).isFile();
    });

    res.json(fileList);
  });
});

// Download file by filename
app.get('/model/:filename', (req, res) => {
  const filePath = path.join(FILES_DIR, req.params.filename);

  if (!fs.existsSync(filePath)) {
    return res.status(404).send('Model not found');
  }

  res.setHeader('Content-Type', 'application/octet-stream');
  res.sendFile(filePath);
});

const logs = []; // global log array

// Connect to Websocket
wss.on('connection', (ws) => {
  console.log('📡 WebSocket client connected.');

  ws.on('message', (message) => {
    try {
      const data = JSON.parse(message.toString());
      const log = {
        timestamp: new Date().toISOString(),
        deviceId: data.deviceId || 'unknown',
        message: data.message || ''
      };
      logs.push(log);

      // Keep only last 500 logs (optional)
      if (logs.length > 500) logs.shift();

      console.log(`[LOG] ${log.timestamp} (${log.deviceId}): ${log.message}`);
    } catch (err) {
      console.error('Invalid WebSocket message:', err);
    }
  });

  ws.on('close', () => {
    console.log('❌ WebSocket client disconnected.');
  });
});

// Send logs to server
app.post('/log', (req, res) => {
  const log = {
    timestamp: new Date().toISOString(),
    deviceId: req.body.deviceId || 'unknown',
    message: req.body.message || '',
  };

  logs.push(log);
  console.log(`[LOG] ${log.timestamp} (${log.deviceId}): ${log.message}`);
  res.json({ message: 'Log received.', log });
});

// Get all logs from server with filter (Product ID)
app.get('/logs', (req, res) => {
  const { deviceId } = req.query;

  if (deviceId) {
    const filteredLogs = logs.filter(
      log => log.deviceId === deviceId // case-sensitive comparison
    );
    return res.json(filteredLogs);
  }
  res.json(logs);
});

// Check current status
app.get('/current', (req, res) => {
  const clientVersion = req.query.version;

  fs.readFile(metadataPath, 'utf-8', (err, data) => {
    if (err) {
      return res.status(500).json({ error: 'Metadata not found' });
    }

    const metadata = JSON.parse(data);
    const currentVersion = metadata.version;
    const filename = metadata.filename;

    if (!clientVersion) {
      return res.json(metadata);
    }

    if (clientVersion === currentVersion) {
      return res.json({ update: false, message: 'Model is up to date.', version: currentVersion });
    } else {
      return res.json({
        update: true,
        version: currentVersion,
        filename: filename,
        message: 'New model available',
        downloadUrl: `/model/${filename}`
      });
    }
  });
});

// Start server
app.listen(PORT, () => {
  console.log(`Server is running on http://localhost:${PORT}`);
});
