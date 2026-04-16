# 📄 AI-Powered Resume Analyzer

> An intelligent, NLP-driven tool that scores your resume against any job description, extracts skills, computes ATS compatibility, and delivers prioritised improvement suggestions — all from a clean Streamlit interface.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit)](https://streamlit.io)
[![spaCy](https://img.shields.io/badge/spaCy-3.7%2B-09A3D5?logo=spacy)](https://spacy.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📌 Project Overview

Most job applications are filtered by **Applicant Tracking Systems (ATS)** before a human recruiter ever sees them. This tool simulates that process by:

1. Parsing your resume (PDF or DOCX)
2. Extracting technical and soft skills using a curated skills database and spaCy
3. Comparing your resume against a job description using **TF-IDF + cosine similarity**
4. Computing a weighted **ATS Score out of 100**
5. Returning a detailed report with **actionable improvement tips**

---

## ✨ Features

| Feature | Details |
|---|---|
| **Resume Parsing** | Supports PDF (PyPDF2) and DOCX (python-docx) with auto-detection |
| **Skill Extraction** | 200+ curated skills across 4 categories using n-gram regex matching |
| **Skill Matching** | Matching / missing / extra skills against the JD |
| **Similarity Score** | TF-IDF bigram vectorisation + cosine similarity (0–100%) |
| **ATS Scoring** | Weighted 4-dimension score: keywords · skill alignment · length · sections |
| **Section Detection** | Checks for Contact, Summary, Experience, Education, Skills, Projects |
| **Improvement Tips** | Prioritised, context-aware suggestions to boost ATS score |
| **Interactive Charts** | Gauge, breakdown bars, donut chart, category bar chart via Plotly |
| **Export Summary** | In-app DataFrame export of all key metrics |

---

## 🏗️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit 1.32+ |
| NLP Processing | spaCy 3.7 (`en_core_web_sm`) |
| ML / Similarity | scikit-learn (TF-IDF, cosine similarity) |
| PDF Parsing | PyPDF2 3.0+ |
| DOCX Parsing | python-docx 1.0+ |
| Charts | Plotly 5.18+ |
| Data Handling | pandas, numpy |

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/AI-Resume-Analyzer.git
cd AI-Resume-Analyzer
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the spaCy language model

```bash
python -m spacy download en_core_web_sm
```

### 5. Run the app

```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 📖 Usage Guide

1. **Upload Resume** — Click the file uploader and select your PDF or DOCX resume.
2. **Paste Job Description** — Copy the full text of the target job posting into the text area.
3. **Click Analyze** — The pipeline runs in ~2–5 seconds.
4. **Review Your Report:**
   - 🔵 **ATS Score** — composite score out of 100 with letter grade
   - 📈 **Score Breakdown** — per-dimension chart (keyword, skills, length, sections)
   - 🟢 **Matching Skills** — skills you already have that the JD requires
   - 🔴 **Missing Skills** — skills in the JD absent from your resume
   - 💡 **Suggestions** — prioritised tips to improve your score

---

## 📁 Project Structure

```
AI-Resume-Analyzer/
├── app.py                     # Streamlit UI (entry point)
├── resume_parser.py           # PDF/DOCX text extraction & cleaning
├── skill_matcher.py           # spaCy NLP + TF-IDF skill matching engine
├── ats_scorer.py              # 4-dimension ATS scoring + suggestions
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── sample_resume.pdf          # Sample resume for quick testing
├── sample_job_description.txt # Sample JD for quick testing
└── utils/
    ├── __init__.py
    └── skills_db.py           # Curated database of 200+ skills
```

---

## 📸 Screenshots

> _Add screenshots of the running app here_

| Upload & Analyze | ATS Score Dashboard |
|---|---|
| _(screenshot)_ | _(screenshot)_ |

| Skills Breakdown | Improvement Suggestions |
|---|---|
| _(screenshot)_ | _(screenshot)_ |

---

## 🔭 Future Improvements

- [ ] **OCR support** — parse image-based / scanned PDFs using Tesseract
- [ ] **Multi-language support** — non-English resume parsing with multilingual spaCy models
- [ ] **Claude AI integration** — use Claude API to generate personalised rewrite suggestions
- [ ] **Cover letter generator** — auto-draft a tailored cover letter from resume + JD
- [ ] **Batch analysis** — compare a single resume against multiple JDs at once
- [ ] **Resume builder** — edit and export an ATS-optimised resume in-app
- [ ] **History & tracking** — save analysis sessions to a local SQLite database
- [ ] **Job board integration** — auto-fetch JD from LinkedIn / Indeed URL
- [ ] **Docker containerisation** — one-command deployment via Docker Compose

---

## 🤝 Contributing

Contributions, bug reports, and feature requests are welcome!

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "feat: add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/ubaid764)
- LinkedIn: [linkedin.com/in/yourprofile](https://linkedin.com/in/ubaidullah-arif/)
- Email: ubaidullaharif764@gmail.com

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <sub>Built with ❤️ using Python, spaCy, scikit-learn, and Streamlit</sub>
</div>
