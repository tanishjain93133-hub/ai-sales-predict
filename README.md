# ⚡ Aether: Premium AI Sales Forecasting Dashboard

[![Python Version](https://img.shields.io/badge/Python-3.9+-purple.svg?style=for-the-badge&logo=python)](https://python.org)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?style=for-the-badge&logo=streamlit)](https://streamlit.io)
[![Plotly Grid](https://img.shields.io/badge/Plotly-3D_Charts-cyan.svg?style=for-the-badge&logo=plotly)](https://plotly.com)
[![Prophet Engine](https://img.shields.io/badge/Prophet-AI_Forecasting-indigo.svg?style=for-the-badge&logo=prophet)](https://facebook.github.io/prophet/)

**Aether** is a high-end, production-ready AI Sales Forecasting and Business Intelligence Dashboard built using Python, Streamlit, and Plotly. Featuring a stunning futuristic dark/neon glassmorphic UI, Aether integrates live data editing, dynamic multi-currency formatting, cascading filtering, and dual-engine time-series forecasting to deliver executive-grade enterprise analytics.

---

## ✨ Features

- **🎮 Live Interactive Data Editor**: 
  - Double-click cells to edit dates, quantities, and prices dynamically.
  - Append new records with standard dropdowns or select rows and press the **Delete** key to clean data.
  - Built-in post-processor sanitizes inputs and recomputes strict business equations in real-time.
- **💱 Smart Dynamic Currency Switching**:
  - Automatically identifies Country contexts: **India (`₹`)**, **USA (`$`)**, and **UK (`£`)**.
  - Formats Indian Rupee metrics using the authentic **Indian Numbering Layout** (e.g. `₹11,64,000` with Lakhs/Crores digit grouping and no decimals for whole totals) while supporting international standard groupings for USD/GBP.
- **🔮 Dual-Engine AI Forecasting Pipeline**:
  - Leverages **Prophet** for seasonal and multi-trend time-series predictions.
  - Automatically falls back to an **Advanced Harmonic Regression Engine** (using Sin/Cos rolling matrices) to map recurring seasonal patterns if compile environments lack local C++ compilers.
  - Dynamic forecasting horizons (30, 90, 180, 365 days) showing 80% shaded confidence interval bands.
- **🌊 Premium Cyberpunk UI**: Frosted glassmorphism containers, animated purple/cyan linear-gradient backdrops, glowing metric indicators, and smooth hover micro-transitions.
- **📊 3D & Advanced Topographical Analytics**:
  - *Sales Trend Line Chart*: Neon-glow filled area lines.
  - *3D Sales Topography Layer*: Depth-scatter mapping Region vs. Product vs. Revenue.
  - *Comparative Demographics*: Region Donuts, Monthly YoY Grouped Bars, and Product rankings.
  - *Resiliency Heatmap*: High-density grid identifying target performance clusters.
- **💡 Generative AI Executive Insights**: Auto-compiles portfolio health indices (0-100), core risk alerts, peak seasonality demand intervals, and actionable strategic bundlings.

---

## 🛠️ Technology Stack

| Library | Primary Use Case |
| :--- | :--- |
| **Python** | Backend & Logic Core |
| **Streamlit** | Futuristic Front-End Server |
| **Pandas** | Ingestion & Telemetry Processing |
| **Plotly** | Responsive neon visuals & 3D topographies |
| **Prophet** | Deep learning seasonal time-series forecasting |
| **NumPy** | Rolling harmonic matrix linear equations |

---

## 📂 Project Directory Structure

```text
AI-Sales-Forecasting-Dashboard/
│
├── app.py                  # Main Streamlit Cyberpunk Dashboard script
├── sales_data.csv          # Self-contained pre-generated sample sales dataset
├── requirements.txt        # Enterprise project library dependencies
├── README.md               # Visual repository documentation & setup guide
├── push_to_git.bat         # Automated local git setup & uploader script
└── .venv/                  # Isolated Python virtual execution environment
```

---

## 🚀 Setup & Installation

Follow these quick commands to set up the dashboard on your local machine:

### 1. Clone the repository
```bash
git clone https://github.com/tanishjain93133-hub/ai-sales-forecasting-dashboard.git
cd ai-sales-forecasting-dashboard
```

### 2. Set up Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the App
```bash
streamlit run app.py
```

The application will host locally and open automatically in your browser at: `http://localhost:8501`.

---

## 📂 Data Formatting Specifications

To load your corporate dataset, structure your columns as follows:

| Date | Product | Country | Region | Quantity | UnitPrice |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `YYYY-MM-DD` | `Text Label` | `USA / India / UK` | `State / Province` | `Integer` | `Float` |

*Note: If Country or Region columns are omitted, Aether's fuzzy auto-detection pipeline will automatically map, impute, and distribute them safely!*

---

## 🔮 Future Improvements

1. **🔒 Enterprise Role-Based Access (RBAC)**: Support OAuth2/SSO authentication.
2. **📈 Multi-Product Prophet Tuning**: Segment forecasting threads to predict individual product demands separately.
3. **🤖 LLM Integration**: Connect OpenAI/Anthropic APIs to read insights aloud and generate fully interactive chat reports.
4. **🔌 Live Database Connectors**: Add PostgreSQL, Snowflake, and BigQuery data pipeline feeds.

---

## 💻 GitHub Portfolio Commands

Once you have created your new repository on GitHub, run these commands inside your project folder to push it:

```bash
# Initialize local repository
git init

# Stage all production assets
git add .

# Create initial commit
git commit -m "Initial commit: Production-ready AI Sales Forecasting Dashboard v5.0"

# Set branch name to main
git branch -M main

# Link local directory to your remote GitHub link
git remote add origin https://github.com/tanishjain93133-hub/ai-sales-forecasting-dashboard.git

# Push code to GitHub
git push -u origin main
```

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

Developed with ⚡ by [Tanish Jain](https://github.com/tanishjain93133-hub).
