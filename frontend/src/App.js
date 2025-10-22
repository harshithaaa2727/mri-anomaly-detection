import React, { useState } from "react";

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleFileChange = (e) => {
    setSelectedFile(e.target.files[0]);
  };

  const handleSubmit = async () => {
    if (!selectedFile) return;
    setLoading(true);
    const formData = new FormData();
    formData.append("file", selectedFile);

    const response = await fetch("http://localhost:8000/detect", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();
    setResults(data);
    setLoading(false);
  };

  return (
    <div style={{
      backgroundColor: "#181818",
      color: "white",
      minHeight: "100vh",
      fontFamily: "Arial, sans-serif",
      padding: 20,
      textAlign: "center"
    }}>
      <h1 style={{ color: "#fafafa", marginBottom: 40, fontWeight: 800, fontSize: 38, textShadow: "0 2px 8px #000" }}>
        MRI Anomaly Detection Demo
      </h1>
      {/* Custom file input */}
      <label style={{
        display: "inline-block",
        background: "linear-gradient(90deg,#232526 0%,#414345 100%)",
        color: "#fafafa",
        borderRadius: 20,
        padding: "12px 28px",
        fontFamily: "Arial, sans-serif",
        fontSize: 15,
        border: "none",
        cursor: "pointer",
        boxShadow: "0px 2px 12px #111",
        marginBottom: 20,
        transition: "background 0.2s"
      }}>
        Choose File
        <input
          type="file"
          accept="image/*"
          onChange={handleFileChange}
          style={{ display: 'none' }}
        />
      </label>
      <br />
      <button
        onClick={handleSubmit}
        style={{
          borderRadius: 20,
          padding: "12px 40px",
          backgroundColor: !selectedFile ? "#444" : "#0066cc",
          color: !selectedFile ? "#999" : "white",
          fontWeight: 600,
          fontSize: 18,
          fontFamily: "Arial, sans-serif",
          border: "none",
          marginTop: 15,
          marginBottom: 18,
          boxShadow: !selectedFile ? "none" : "0px 3px 14px #000c",
          cursor: !selectedFile ? "not-allowed" : "pointer",
          transition: "background 0.2s, color 0.2s"
        }}
        disabled={!selectedFile || loading}
        onMouseDown={e => e.target.style.backgroundColor = "#004080"}
        onMouseUp={e => e.target.style.backgroundColor = "#0066cc"}
      >
        {loading ? "Processing..." : "Detect Anomaly"}
      </button>

      {results && (
        <div style={{
          marginTop: 30,
          background: "#222326",
          borderRadius: "22px",
          boxShadow: "0 2px 18px #131313a8",
          padding: "30px"
        }}>
          <h3 style={{ color: "#FFDC60", marginBottom: 12 }}>
            Anomaly Score: {results.anomaly_score.toFixed(4)}
          </h3>
          <div style={{ display: "flex", justifyContent: "center", gap: 36 }}>
            <div>
              <p style={{color:"#bababa"}}>Input Image</p>
              <img alt="input" src={`data:image/png;base64,${results.input_img}`}
                style={{ borderRadius: 16, maxWidth: 256, boxShadow:"0 2px 9px #222" }} />
            </div>
            <div>
              <p style={{color:"#bababa"}}>Reconstruction</p>
              <img alt="reconstruction" src={`data:image/png;base64,${results.reconstruction}`}
                style={{ borderRadius: 16, maxWidth: 256, boxShadow:"0 2px 9px #222" }} />
            </div>
            <div>
              <p style={{color:"#FABFB6"}}>Anomaly Map</p>
              <img alt="anomalyMap" src={`data:image/png;base64,${results.anomaly_map}`}
                style={{ borderRadius: 16, maxWidth: 256, boxShadow:"0 2px 9px #222" }} />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
