import React, { useState, useEffect, useRef } from 'react';
import {
  Shield,
  ShieldAlert,
  Upload,
  Bell,
  Mail,
  BarChart3,
  CalendarDays,
  Clock3,
  History,
  RefreshCw,
  Trash2,
  Edit2,
  CheckCircle2,
  AlertTriangle,
  RotateCcw,
  FileImage,
  Volume2,
  VolumeX
} from 'lucide-react';
import { audioAlert } from './services/audioAlert';

export default function App() {
  const [uploadedImage, setUploadedImage] = useState(null);
  const [uploadedFileName, setUploadedFileName] = useState('');
  const [chartMode, setChartMode] = useState('hourly');

  // Detection states
  const [isScanning, setIsScanning] = useState(false);
  const [detectionResult, setDetectionResult] = useState(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [backendModelType, setBackendModelType] = useState('');
  const [backendModelFile, setBackendModelFile] = useState('');

  const canvasRef = useRef(null);
  const imgRef = useRef(null);
  const fileInputRef = useRef(null);

  // History & stats
  const [history, setHistory] = useState([]);
  const [stats, setStats] = useState({
    total_detected: 0,
    total_scans: 0,
    last_detected_time: 'None Yet',
    hourly_chart: [],
    daily_chart: []
  });

  const [contacts, setContacts] = useState({
    to_email: '',
    smtp_user: '',
    has_smtp_password: false,
    smtp_configured: false
  });
  const [isEditModalOpen, setIsEditModalOpen] = useState(false);
  const [editEmail, setEditEmail] = useState('');
  const [editSmtpPassword, setEditSmtpPassword] = useState('');
  const [alertNotice, setAlertNotice] = useState(null);

  // Fetch initial data
  useEffect(() => {
    fetchBackendData();
    const interval = setInterval(fetchBackendData, 5000);
    return () => clearInterval(interval);
  }, []);

  const fetchBackendData = async () => {
    try {
      const healthRes = await fetch('/api/health');
      if (healthRes.ok) {
        const healthData = await healthRes.json();
        setBackendOnline(true);
        setBackendModelType(healthData.model_type || 'Model type unavailable');
        setBackendModelFile(healthData.model_file || 'Model file unavailable');
      } else {
        setBackendOnline(false);
        setBackendModelType('');
        setBackendModelFile('');
      }

      const configRes = await fetch('/api/config');
      if (configRes.ok) {
        const configData = await configRes.json();
        setContacts((prev) => ({ ...prev, ...configData }));
      }

      const statsRes = await fetch('/api/stats');
      if (statsRes.ok) {
        const statsData = await statsRes.json();
        setStats(statsData);
      }

      const histRes = await fetch('/api/history');
      if (histRes.ok) {
        const histData = await histRes.json();
        setHistory(histData.history || []);
      }
    } catch (err) {
      setBackendOnline(false);
      setBackendModelType('');
      setBackendModelFile('');
    }
  };

  // Run detection on uploaded file or base64 image
  const runDetectionOnBase64 = async (base64Img, sourceName = 'User Photo') => {
    setIsScanning(true);
    try {
      const res = await fetch('/api/detect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: base64Img, source: sourceName })
      });
      const data = await res.json();
      setDetectionResult(data);
      fetchBackendData();
      drawBoxesOnCanvas(data.detections || [], data.image_width, data.image_height);

      // TRIGGER AUDIBLE SIREN ALARM & NOTIFICATION IF RODENT DETECTED
      if (data.has_rodent) {
        audioAlert.triggerRodentAlarm(3.5);

        if (data.alarm_status) {
          const em = data.alarm_status.email;
          let bannerMsg = 'Rodent detected. Siren activated. ';
          if (em?.status === 'sent') {
            bannerMsg += 'Email alert sent.';
          } else if (em?.status === 'error') {
            bannerMsg += `Email delivery failed: ${em.detail}`;
          } else if (em?.status === 'simulated') {
            bannerMsg += 'Email alert simulated; configure SMTP for delivery.';
          }
          setAlertNotice({ message: bannerMsg, type: 'danger' });
          setTimeout(() => setAlertNotice(null), 10000);
        }

        if (typeof Notification !== 'undefined' && Notification.permission === 'granted') {
          new Notification('Rodent detected', {
            body: `Rodent spotted with ${data.confidence}% confidence! Check surveillance dashboard.`,
            icon: '/models/favicon.ico'
          });
        } else if (typeof Notification !== 'undefined' && Notification.permission !== 'denied') {
          Notification.requestPermission();
        }
      }
    } catch (err) {
      console.error('Detection error:', err);
    } finally {
      setIsScanning(false);
    }
  };

  // Draw bounding boxes on overlay canvas scaled to match object-fit: contain image dimensions
  const drawBoxesOnCanvas = (detections = [], imgWidth = null, imgHeight = null) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const boxW = canvas.clientWidth || 640;
    const boxH = canvas.clientHeight || 480;
    if (canvas.width !== boxW) canvas.width = boxW;
    if (canvas.height !== boxH) canvas.height = boxH;

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (detections.length === 0) return;

    const natW = imgRef.current?.naturalWidth || imgWidth || boxW;
    const natH = imgRef.current?.naturalHeight || imgHeight || boxH;
    const scale = Math.min(boxW / natW, boxH / natH);
    const offsetX = (boxW - natW * scale) / 2;
    const offsetY = (boxH - natH * scale) / 2;

    detections.forEach((det) => {
      const { x, y, width, height } = det.bbox;
      const dx = offsetX + x * scale;
      const dy = offsetY + y * scale;
      const dw = width * scale;
      const dh = height * scale;

      // Draw single clean red rodent bounding box
      ctx.strokeStyle = '#dc2626';
      ctx.lineWidth = 3;
      ctx.strokeRect(dx, dy, dw, dh);

      // Label background (kept inside canvas if box touches top edge)
      const shortClass = det.class && det.class !== 'Rodent (Mouse/Rat)' ? det.class : 'Rodent';
      const label = `${shortClass}: ${det.confidence}%`;
      ctx.font = 'bold 14px sans-serif';
      const textWidth = ctx.measureText(label).width;
      const labelY = dy >= 24 ? dy - 24 : dy;

      ctx.fillStyle = '#dc2626';
      ctx.fillRect(dx, labelY, textWidth + 12, 24);

      ctx.fillStyle = '#ffffff';
      ctx.fillText(label, dx + 6, labelY + 17);
    });
  };

  useEffect(() => {
    const handleResize = () => {
      if (detectionResult) {
        drawBoxesOnCanvas(
          detectionResult.detections || [],
          detectionResult.image_width,
          detectionResult.image_height
        );
      }
    };
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, [detectionResult]);

  // Handle image upload from user
  const handleFileUpload = (e) => {
    audioAlert.initContext();
    const file = e.target.files?.[0];
    if (file) {
      setUploadedFileName(file.name);
      setDetectionResult(null);
      drawBoxesOnCanvas([]);
      const reader = new FileReader();
      reader.onload = (uploadEvt) => {
        const b64 = uploadEvt.target.result;
        setUploadedImage(b64);
        runDetectionOnBase64(b64, file.name);
      };
      reader.readAsDataURL(file);
    }
  };

  // Reset Count & History completely to 0
  const handleResetCounts = async () => {
    if (confirm('Are you sure you want to reset the rodent detected count and history to 0?')) {
      try {
        const res = await fetch('/api/reset-count', { method: 'POST' });
        if (res.ok) {
          audioAlert.stopAlarm();
          setDetectionResult(null);
          setHistory([]);
          setStats({
            total_detected: 0,
            total_scans: 0,
            last_detected_time: 'None Yet',
            hourly_chart: [],
            daily_chart: []
          });
          const canvas = canvasRef.current;
          if (canvas) {
            const ctx = canvas.getContext('2d');
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
          setAlertNotice({ message: 'Detection counts and history have been reset.', type: 'success' });
          setTimeout(() => setAlertNotice(null), 4000);
          fetchBackendData();
        }
      } catch (err) {
        alert('Failed to reset counts: ' + err.message);
      }
    }
  };

  // Send a test email without triggering the siren.
  const handleTestEmail = async () => {
    try {
      const res = await fetch('/api/test-email', { method: 'POST' });
      const data = await res.json();
      const emailSent = data.email?.status === 'sent';
      const msg = emailSent
        ? `Test email sent to ${data.target_email}.`
        : `Email test failed: ${data.email?.detail || 'Check the backend configuration and logs.'}`;
      setAlertNotice({ message: msg, type: emailSent ? 'success' : 'warning' });
      setTimeout(() => setAlertNotice(null), 8000);
    } catch (err) {
      alert('Failed to test email alert: ' + err.message);
    }
  };

  // Save edited pre-defined contact details
  const handleSaveContacts = async (e) => {
    e.preventDefault();
    try {
      const res = await fetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          to_email: editEmail,
          smtp_password: editSmtpPassword
        })
      });
      if (res.ok) {
        const resData = await res.json();
        setContacts((prev) => ({ ...prev, ...resData.config }));
        setIsEditModalOpen(false);
        setAlertNotice({ message: 'Email alert configuration saved.', type: 'success' });
        setTimeout(() => setAlertNotice(null), 4500);
      }
    } catch (err) {
      alert('Failed to update config: ' + err.message);
    }
  };

  const chartData = chartMode === 'hourly' ? stats.hourly_chart || [] : stats.daily_chart || [];
  const maxChartCount = Math.max(1, ...chartData.map((item) => item.count));

  return (
    <div className="app-container">
      {/* System header */}
      <header className="system-header">
        <div className="header-title-box">
          <h1>
            <span className="brand-mark"><Shield size={23} strokeWidth={2.2} /></span>
            Rodent Sentinel
          </h1>
          <p>Detection, alerting, and incident monitoring</p>
        </div>

        <div className="header-meta">
          <div className={`meta-pill service-status ${backendOnline ? 'online' : 'offline'}`}>
            <span
              className="dot"
              style={{ backgroundColor: backendOnline ? '#22c55e' : '#ef4444' }}
            />
            <span>Detection service</span>
            <strong>{backendOnline ? 'Online' : 'Offline'}</strong>
          </div>

          <div
            className="meta-pill model-status"
            title={backendOnline ? backendModelType : 'Model information is available when the backend connects'}
          >
            <span className="model-label">Active model</span>
            <strong>{backendOnline ? backendModelType || 'Loading…' : 'Unavailable'}</strong>
            {backendOnline && <span className="model-file">{backendModelFile}</span>}
          </div>

          <button onClick={handleResetCounts} className="btn btn-header-reset btn-sm" title="Reset all counts to 0">
            <RotateCcw size={13} />
            Reset data
          </button>
        </div>
      </header>

      {/* Email Alert Configuration */}
      <div className="contacts-bar">
        <div className="contacts-info">
          <div className="contact-item">
            <Mail size={16} className="text-primary" />
            <span className="contact-label">Alert recipient</span>
            <span className="contact-value">{contacts.to_email}</span>
          </div>
        </div>

        <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
          <button
            onClick={() => {
              setEditEmail(contacts.to_email || '');
              setEditSmtpPassword('');
              setIsEditModalOpen(true);
            }}
            className="btn btn-outline btn-sm"
            title="Edit recipient and SMTP credentials"
          >
            <Edit2 size={13} />
            Email settings
          </button>

          <button
            onClick={() => {
              audioAlert.initContext();
              audioAlert.triggerRodentAlarm(3);
              setAlertNotice({ message: 'Siren test is active.', type: 'info' });
              setTimeout(() => setAlertNotice(null), 3500);
            }}
            className="btn btn-danger btn-sm"
            title="Test audible siren sound"
          >
            <Volume2 size={13} />
            Test Siren
          </button>

          <button onClick={handleTestEmail} className="btn btn-primary btn-sm">
            <Bell size={13} />
            Test Email Alert
          </button>

        </div>
      </div>

      {alertNotice && (
        <div className={`system-notice ${alertNotice.type}`} role="status">
          {alertNotice.type === 'danger' || alertNotice.type === 'warning'
            ? <AlertTriangle size={18} />
            : <CheckCircle2 size={18} />}
          <span>{alertNotice.message}</span>
        </div>
      )}

      {/* Statistics Cards - Total Detected & History Overview */}
      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-icon red">
            <ShieldAlert size={26} />
          </div>
          <div className="stat-data">
            <h3>Rodents detected</h3>
            <div className="stat-number">{stats.total_detected}</div>
            <div className="stat-sub">Confirmed detections</div>
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-icon blue">
            <RefreshCw size={26} />
          </div>
          <div className="stat-data">
            <h3>Images analyzed</h3>
            <div className="stat-number">{stats.total_scans}</div>
            <div className="stat-sub">Total scans processed</div>
          </div>
        </div>

        <div className="stat-card">
          <div className={`stat-icon ${detectionResult?.has_rodent ? 'red' : 'green'}`}>
            {detectionResult?.has_rodent ? <AlertTriangle size={26} /> : <CheckCircle2 size={26} />}
          </div>
          <div className="stat-data">
            <h3>Latest scan</h3>
            <div
              className="stat-number"
              style={{
                fontSize: '1.25rem',
                color: detectionResult?.has_rodent ? '#dc2626' : '#16a34a'
              }}
            >
              {detectionResult
                ? detectionResult.has_rodent
                  ? 'Rodent Detected!'
                  : 'No Rodent Detected'
                : 'Ready to Scan'}
            </div>
            <div className="stat-sub">
              {detectionResult?.has_rodent
                ? `${detectionResult.confidence}% confidence`
                : 'Area is completely clear'}
            </div>
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-icon amber">
            <History size={26} />
          </div>
          <div className="stat-data">
            <h3>Last Detection Time</h3>
            <div className="stat-number" style={{ fontSize: '1.05rem', marginTop: '6px' }}>
              {stats.last_detected_time}
            </div>
            <div className="stat-sub">Logged in incident history</div>
          </div>
        </div>
      </div>

      {/* Main workspace */}
      <div className="main-workspace">
        {/* Image scanner */}
        <div className="card">
          <div className="card-header">
            <h2>
              <FileImage size={18} />
              Image detection
            </h2>

            <div style={{ display: 'flex', gap: '8px' }}>
              {uploadedImage && (
                <button
                  onClick={() => runDetectionOnBase64(uploadedImage, uploadedFileName)}
                  disabled={isScanning}
                  className="btn btn-outline btn-sm"
                >
                  <RefreshCw size={13} className={isScanning ? 'animate-spin' : ''} />
                  {isScanning ? 'Inferencing...' : 'Re-Scan Image'}
                </button>
              )}
            </div>
          </div>

          <div className="card-body">
            <div className="viewport-box">
              {uploadedImage ? (
                <img
                  ref={imgRef}
                  src={uploadedImage}
                  alt="User Upload"
                  className="viewport-media"
                  onLoad={() => {
                    if (detectionResult) {
                      drawBoxesOnCanvas(
                        detectionResult.detections || [],
                        detectionResult.image_width,
                        detectionResult.image_height
                      );
                    }
                  }}
                />
              ) : (
                <div
                  className="viewport-placeholder"
                  onClick={() => fileInputRef.current?.click()}
                  style={{ cursor: 'pointer' }}
                >
                  <FileImage size={46} style={{ color: '#3b82f6', marginBottom: '8px' }} />
                  <p style={{ fontWeight: '600', color: '#1e293b' }}>
                    Click here to insert your photo
                  </p>
                  <p style={{ fontSize: '0.82rem', color: '#64748b', marginTop: '4px' }}>
                    Supports JPG, PNG, WEBP files
                  </p>
                </div>
              )}

              {/* Bounding Box Canvas Overlay */}
              <canvas
                ref={canvasRef}
                width={640}
                height={480}
                className="viewport-canvas"
              />
            </div>

            <div className="upload-actions">
              <input
                type="file"
                ref={fileInputRef}
                accept="image/*"
                onChange={handleFileUpload}
                style={{ display: 'none' }}
              />
              <button
                onClick={() => fileInputRef.current?.click()}
                className="btn btn-primary"
                disabled={isScanning}
              >
                <Upload size={16} />
                {uploadedImage ? 'Choose another image' : 'Select an image'}
              </button>
              <span className="selected-file">
                {uploadedFileName || 'JPG, PNG, or WEBP'}
              </span>
            </div>

            {/* WORKFLOW DETECTION RESULT */}
            {detectionResult && (
              <div
                className={`alert-banner ${
                  detectionResult.has_rodent ? 'rodent' : 'clean'
                }`}
              >
                <div className="alert-banner-icon">
                  {detectionResult.has_rodent
                    ? <AlertTriangle size={22} />
                    : <CheckCircle2 size={22} />}
                </div>
                <div className="alert-banner-content">
                  <h4>{detectionResult.message}</h4>
                  <p>
                    {detectionResult.has_rodent
                      ? `YOLO identified ${detectionResult.count} rodent(s) in this image with ${detectionResult.confidence}% confidence. ${
                          detectionResult.alarm_status?.email?.status === 'sent'
                            ? `An email alert was sent to ${contacts.to_email}.`
                            : detectionResult.alarm_status?.email?.status === 'error'
                              ? `Email delivery failed: ${detectionResult.alarm_status.email.detail}`
                              : 'Email alert was simulated. Configure SMTP to send live emails.'
                        }`
                      : 'The scanned image is completely clear. No rodents detected.'}
                  </p>
                  <div className="alert-banner-meta">
                    <span>Time: {detectionResult.timestamp}</span>
                    {detectionResult.has_rodent && (
                      <>
                        <span>Rodents: {detectionResult.count}</span>
                        {detectionResult.detections?.length > 0 && (
                          <span>
                            Species: {[...new Set(detectionResult.detections.map((d) =>
                              d.class === 'Rodent (Mouse/Rat)' ? 'Rodent' : (d.class || 'Rodent')
                            ))].join(', ')}
                          </span>
                        )}
                        <span>Confidence: {detectionResult.confidence}%</span>
                        <span>Siren: Activated</span>
                        <span>Email: {detectionResult.alarm_status?.email?.status || 'Not reported'}</span>
                      </>
                    )}
                  </div>

                  {detectionResult.has_rodent && (
                    <div style={{ marginTop: '10px', display: 'flex', gap: '8px' }}>
                      <button
                        onClick={() => {
                          audioAlert.initContext();
                          audioAlert.triggerRodentAlarm(3.5);
                        }}
                        className="btn btn-danger btn-sm"
                      >
                        <Volume2 size={13} /> Re-Sound Siren
                      </button>
                      <button
                        onClick={() => audioAlert.stopAlarm()}
                        className="btn btn-outline btn-sm"
                      >
                        <VolumeX size={13} /> Silence Siren
                      </button>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Detection frequency */}
        <div className="card">
          <div className="card-header">
            <h2>
              <BarChart3 size={18} />
              Detection frequency
            </h2>
            <div className="chart-toggle" role="group" aria-label="Detection frequency interval">
              <button
                type="button"
                className={chartMode === 'hourly' ? 'active' : ''}
                aria-pressed={chartMode === 'hourly'}
                onClick={() => setChartMode('hourly')}
              >
                <Clock3 size={14} /> By hour
              </button>
              <button
                type="button"
                className={chartMode === 'daily' ? 'active' : ''}
                aria-pressed={chartMode === 'daily'}
                onClick={() => setChartMode('daily')}
              >
                <CalendarDays size={14} /> By date
              </button>
            </div>
          </div>

          <div className="card-body">
            <p className="chart-caption">
              Rodents detected {chartMode === 'hourly' ? 'in the last 24 hours' : 'over the last 7 days'}.
            </p>

            <div className="chart-box">
              <div className={`bar-chart-visual ${chartMode}`}>
                {chartData.map((col, index) => {
                  const heightPercent =
                    maxChartCount > 0 ? Math.round((col.count / maxChartCount) * 100) : 0;
                  return (
                    <div key={col.label} className="bar-column" title={`${col.title || col.label}: ${col.count} rodent(s)`}>
                      <div
                        className="bar-fill"
                        style={{
                          height: `${Math.max(4, heightPercent)}%`
                        }}
                      >
                        {col.count > 0 && <span className="bar-value">{col.count}</span>}
                      </div>
                      <span className="bar-label">{col.label}</span>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="frequency-summary">
              <div><span>Total rodents</span><strong>{stats.total_detected}</strong></div>
              <div><span>Incidents</span><strong>{history.length}</strong></div>
              <div><span>Scans</span><strong>{stats.total_scans}</strong></div>
            </div>
          </div>
        </div>
      </div>

      {/* Detection History Table */}
      <div className="card">
        <div className="card-header">
          <h2>
            <History size={18} />
            Incident history
          </h2>

          <div style={{ display: 'flex', gap: '8px' }}>
            <button onClick={handleResetCounts} className="btn btn-outline btn-sm">
              <RotateCcw size={13} />
              Reset All Counts
            </button>
          </div>
        </div>

        <div className="card-body" style={{ padding: '0' }}>
          <div className="history-table-wrapper">
            <table className="history-table">
              <thead>
                <tr>
                  <th>Incident ID</th>
                  <th>Detection Status</th>
                  <th>Rodents Count</th>
                  <th>Confidence</th>
                  <th>Time When Detected</th>
                  <th>Source</th>
                  <th>Email Sent To</th>
                  <th>Evidence Snapshot</th>
                </tr>
              </thead>
              <tbody>
                {history.length > 0 ? (
                  history.map((item) => (
                    <tr key={item.id}>
                      <td style={{ fontFamily: 'monospace', fontWeight: '600' }}>{item.id}</td>
                      <td>
                        <span className="status-badge danger">
                          {item.status || 'Rodent detected'}
                        </span>
                      </td>
                      <td>
                        <strong>{item.count || 1}</strong>
                      </td>
                      <td>{item.confidence}%</td>
                      <td>
                        <strong style={{ color: '#1e293b' }}>{item.timestamp}</strong>
                      </td>
                      <td>{item.source || 'Photo'}</td>
                      <td style={{ fontSize: '0.8rem', color: '#475569' }}>
                        <div>{item.alarm_sent_to?.email || contacts.to_email}</div>
                      </td>
                      <td>
                        {item.snapshot ? (
                          <img
                            src={item.snapshot}
                            alt="Evidence"
                            className="thumb-preview"
                            title="Click to inspect snapshot"
                            onClick={() => window.open(item.snapshot)}
                            style={{ cursor: 'pointer' }}
                          />
                        ) : (
                          <span style={{ color: '#94a3b8', fontSize: '0.8rem' }}>None</span>
                        )}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={8} className="empty-state">
                      No rodent detections recorded yet. Upload an image to start.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Pre-defined Contact Configuration Modal */}
      {isEditModalOpen && (
        <div className="modal-backdrop">
          <div className="modal-dialog contacts-modal">
            <div className="modal-header">
              <h3 style={{ fontSize: '1.1rem', fontWeight: '600' }}>Configure Email Alerts</h3>
              <button
                onClick={() => setIsEditModalOpen(false)}
                style={{
                  background: 'none',
                  border: 'none',
                  fontSize: '1.2rem',
                  cursor: 'pointer',
                  color: '#64748b'
                }}
              >
                ✕
              </button>
            </div>

            <form onSubmit={handleSaveContacts}>
              <div className="modal-body">
                <p style={{ fontSize: '0.85rem', color: '#64748b', marginBottom: '16px' }}>
                Set the recipient and Gmail App Password. The sender account is fixed in the backend.
                </p>

                <div className="form-group">
                  <label>Receiving Alert Email Address</label>
                  <input
                    type="email"
                    value={editEmail}
                    onChange={(e) => setEditEmail(e.target.value)}
                    className="form-control"
                    placeholder="you@example.com"
                  />
                  <small style={{ color: '#64748b', fontSize: '0.78rem' }}>Where rodent emergency alerts will be delivered.</small>
                </div>

                <div style={{ margin: '16px 0', borderTop: '1px solid #e2e8f0', paddingTop: '14px' }}>
                  <h4 style={{ fontSize: '0.9rem', color: '#1e293b', marginBottom: '10px' }}>
                    Live Gmail SMTP configuration
                  </h4>

                  <div className="form-group">
                    <label>Fixed Sending Gmail Account</label>
                    <input
                      type="email"
                      value={contacts.smtp_user}
                      className="form-control"
                      readOnly
                    />
                  </div>

                  <div className="form-group">
                    <label>Gmail 16-Character App Password</label>
                    <input
                      type="password"
                      value={editSmtpPassword}
                      onChange={(e) => setEditSmtpPassword(e.target.value)}
                      className="form-control"
                      placeholder="e.g. abcd efgh ijkl mnop"
                    />
                    <small style={{ color: '#64748b', fontSize: '0.78rem', display: 'block', marginTop: '4px' }}>
                      Paste it here. Create it from Google Account -&gt; Security -&gt; 2-Step Verification -&gt; App Passwords.
                    </small>
                  </div>
                </div>

              </div>

              <div className="modal-footer">
                <button
                  type="button"
                  onClick={() => setIsEditModalOpen(false)}
                  className="btn btn-outline btn-sm"
                >
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary btn-sm">
                  Save & Apply Now
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
