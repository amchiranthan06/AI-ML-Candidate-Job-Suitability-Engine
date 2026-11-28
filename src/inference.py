"""
Inference Module for Candidate-Job Suitability.
Implements the required callable Python function:
predict(resume: str, job_description: str) -> dict
returning a JSON-serializable dictionary with comprehensive match intelligence.
"""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import sys
import json
import joblib
import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Ensure modules are registered in sys.modules to prevent name collisions with the 'models/' folder during unpickling
import importlib.util
for _mod in ['models', 'features', 'preprocessor', 'skills_taxonomy']:
    _mod_path = os.path.join(SRC_DIR, f'{_mod}.py')
    if os.path.exists(_mod_path):
        _spec = importlib.util.spec_from_file_location(_mod, _mod_path)
        _m = importlib.util.module_from_spec(_spec)
        sys.modules[_mod] = _m
        _spec.loader.exec_module(_m)

from features import FeaturePipeline, FEATURE_NAMES
from preprocessor import clean_text
from models import EnsembleTreeSuitabilityModel
import pandas as pd

# Paths to serialized artifacts
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
if not os.path.exists(MODELS_DIR):
    # Fallback to models/ if saved_models/ doesn't exist
    MODELS_DIR = os.path.join(BASE_DIR, "models")

PIPELINE_PATH = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")

_PIPELINE = None
_MODEL = None


def get_pipeline_and_model():
    """
    Lazy loader with robust cross-platform fallback for feature pipeline and champion model.
    Attempts joblib load first; if cross-platform/pickle version incompatibilities occur
    (e.g. Streamlit Cloud Linux Python 3.14 vs Windows Python 3.10), seamlessly fits
    the pipeline on data/train.csv and caches in memory.
    """
    global _PIPELINE, _MODEL
    if _PIPELINE is not None and _MODEL is not None:
        return _PIPELINE, _MODEL

    loaded_ok = False
    if os.path.exists(PIPELINE_PATH) and os.path.exists(MODEL_PATH):
        try:
            _PIPELINE = FeaturePipeline.load(PIPELINE_PATH)
            _MODEL = joblib.load(MODEL_PATH)
            loaded_ok = True
        except Exception as e:
            print(f"Notice: Pre-saved artifact loading bypassed ({e}). Initializing in-memory model on dataset...")
            _PIPELINE = None
            _MODEL = None

    if not loaded_ok:
        train_path = os.path.join(BASE_DIR, "data", "train.csv")
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Training dataset not found at {train_path}")
        train_df = pd.read_csv(train_path)
        
        _PIPELINE = FeaturePipeline(n_components_svd=25)
        _PIPELINE.fit(train_df["resume_text"].tolist(), train_df["job_description"].tolist())
        X_train, _ = _PIPELINE.transform_dataframe(train_df, fit_scaler=True)
        
        y_train_class = train_df["ground_truth_suitability"].values
        y_train_score = train_df["ground_truth_score"].values
        
        _MODEL = EnsembleTreeSuitabilityModel(max_iter=160, learning_rate=0.07, max_depth=5)
        _MODEL.fit(X_train, y_train_class, y_train_score)

    return _PIPELINE, _MODEL


def predict(resume: str, job_description: str) -> dict:
    """
    Evaluates candidate-job suitability from plain text inputs.
    
    Parameters:
        resume (str): Full text of the candidate's resume.
        job_description (str): Full text of the target job posting.
        
    Returns:
        dict: A strictly JSON-serializable dictionary containing:
            - matching_score (float, 0-100)
            - suitability (str: 'Suitable', 'Partially Suitable', or 'Unsuitable')
            - matched_skills (list of str)
            - missing_mandatory_requirements (list of str)
            - experience_assessment (dict)
            - qualification_assessment (dict)
            - prediction_explanation (str)
            - risk_flags (list of str)
            - confidence_probabilities (dict)
    """
    if not isinstance(resume, str) or not resume.strip():
        return {
            "error": "Empty or invalid resume input.",
            "matching_score": 0.0,
            "suitability": "Unsuitable",
            "matched_skills": [],
            "missing_mandatory_requirements": [],
            "experience_assessment": {"assessment": "No resume provided"},
            "qualification_assessment": {"assessment": "No resume provided"},
            "prediction_explanation": "Evaluation failed: input resume text was blank."
        }
        
    if not isinstance(job_description, str) or not job_description.strip():
        return {
            "error": "Empty or invalid job description input.",
            "matching_score": 0.0,
            "suitability": "Unsuitable",
            "matched_skills": [],
            "missing_mandatory_requirements": [],
            "experience_assessment": {"assessment": "No job description provided"},
            "qualification_assessment": {"assessment": "No job description provided"},
            "prediction_explanation": "Evaluation failed: input job description text was blank."
        }

    pipeline, model = get_pipeline_and_model()

    # 1. Feature extraction
    f_dict = pipeline.extract_pair_features(resume, job_description)
    raw_vec = np.array([[f_dict[col] for col in FEATURE_NAMES]], dtype=np.float32)
    X_scaled = pipeline.scaler.transform(raw_vec)

    # 2. Model Inference
    pred_class = model.predict(X_scaled)[0]
    pred_score = float(np.round(model.predict_score(X_scaled)[0], 1))
    pred_score = max(0.0, min(100.0, pred_score))

    # Probabilities
    probs = model.predict_proba(X_scaled)[0]
    classes = list(getattr(model, "classes_", ["Partially Suitable", "Suitable", "Unsuitable"]))
    conf_dict = {cls: round(float(p), 3) for cls, p in zip(classes, probs)}

    # 3. Assess Experience & Distinguish Missing Info
    cand_exp = f_dict["_cand_exp_raw"]
    req_exp = f_dict["_req_exp_raw"]
    
    if cand_exp < 0:
        exp_status = "Unspecified / Missing Information"
        exp_delta = None
        exp_desc = (
            f"The candidate's explicit tenure was omitted in the resume. "
            f"The job requires at least {req_exp:.1f} years. "
            "Evaluated neutrally without assuming confirmed mismatch, but requires manual timeline verification."
        )
    elif cand_exp >= req_exp:
        exp_status = "Meets or Exceeds Requirement"
        exp_delta = round(cand_exp - req_exp, 1)
        exp_desc = f"Candidate has {cand_exp:.1f} years experience, satisfying the {req_exp:.1f} years requirement (+{exp_delta:.1f} yrs surplus)."
    else:
        exp_status = "Experience Deficit"
        exp_delta = round(cand_exp - req_exp, 1)
        exp_desc = f"Candidate has {cand_exp:.1f} years experience, falling short of the {req_exp:.1f} years requirement ({exp_delta:.1f} yrs deficit)."

    experience_assessment = {
        "candidate_experience_years": None if cand_exp < 0 else round(cand_exp, 1),
        "required_experience_years": round(req_exp, 1),
        "experience_delta_years": exp_delta,
        "status": exp_status,
        "assessment": exp_desc
    }

    # 4. Assess Education & Qualifications
    deg_names = {4: "Ph.D. / Doctorate", 3: "Master's / Postgraduate", 2: "Bachelor's / Undergraduate", 1: "Diploma", 0: "Unspecified"}
    cand_deg = deg_names.get(f_dict["_cand_deg_lvl"], "Unspecified")
    req_deg = deg_names.get(f_dict["_req_deg_lvl"], "Bachelor's / Undergraduate")
    meets_qual = bool(f_dict["meets_education"] == 1.0)
    
    if meets_qual:
        qual_desc = f"Candidate holds {cand_deg}, satisfying the role benchmark ({req_deg})."
    else:
        qual_desc = f"Candidate qualification ({cand_deg}) is below the requested level ({req_deg})."

    qualification_assessment = {
        "candidate_degree": cand_deg,
        "required_degree": req_deg,
        "meets_qualification": meets_qual,
        "assessment": qual_desc
    }

    # 5. Risk and Anomaly Flags
    risk_flags = []
    if f_dict["stuffer_penalty_flag"] == 1.0:
        risk_flags.append("KEYWORD_STUFFER_SUSPECTED: High buzzword count with shallow recorded experience.")
    if f_dict["is_exp_missing"] == 1.0:
        risk_flags.append("MISSING_EXPERIENCE_TIMELINE: Exact years of experience not explicitly stated.")
    if f_dict["missing_mandatory_count"] > 0:
        risk_flags.append(f"MISSING_MANDATORY_REQUIREMENTS: Lacks {int(f_dict['missing_mandatory_count'])} critical prerequisite skill(s).")
    if cand_exp >= 12.0 and req_exp <= 3.0:
        risk_flags.append("OVERQUALIFICATION_RISK: Candidate tenure substantially exceeds junior role profile.")

    # 6. Rationale & Explanation
    matched_skills = f_dict["_matched_skills"]
    missing_mandatory = f_dict["_missing_mandatory"]
    
    expl_parts = [
        f"Suitability awarded: {pred_class} with a composite match score of {pred_score:.1f}/100.",
        f"• Matched Skills ({len(matched_skills)}): {', '.join(matched_skills) if matched_skills else 'None detected'}.",
    ]
    if missing_mandatory:
        expl_parts.append(f"• Non-Negotiable Gaps ({len(missing_mandatory)}): Missing mandatory requirements: {', '.join(missing_mandatory)}.")
    else:
        expl_parts.append("• Mandatory Requirements: All detected mandatory skills are satisfied.")

    expl_parts.append(f"• Experience: {exp_desc}")
    expl_parts.append(f"• Education: {qual_desc}")
    
    if risk_flags:
        expl_parts.append(f"• Observations: {'; '.join(risk_flags)}")

    explanation = "\n".join(expl_parts)

    output = {
        "matching_score": pred_score,
        "suitability": pred_class,
        "matched_skills": matched_skills,
        "missing_mandatory_requirements": missing_mandatory,
        "experience_assessment": experience_assessment,
        "qualification_assessment": qualification_assessment,
        "prediction_explanation": explanation,
        "risk_flags": risk_flags,
        "confidence_probabilities": conf_dict
    }

    # Verify JSON serializability
    json.dumps(output)
    return output


if __name__ == "__main__":
    sample_resume = """
    Pooja Patel
    Email: pooja.patel@example.com | Phone: +91-9876543210
    
    PROFESSIONAL SUMMARY:
    Experienced Machine Learning Engineer with 4.5 years of industry experience building, training, 
    and deploying scalable deep learning models. Proficient in Python, PyTorch, Scikit-learn, 
    Docker, and MLOps pipelines.
    
    EDUCATION:
    B.Tech in Computer Science and Engineering, IIT Madras (2021)
    
    EXPERIENCE:
    ML Engineer | TechCorp | 2021 - Present (4.5 years)
    - Designed PyTorch transformer models for NLP document classification.
    - Automated ML pipelines with Docker and MLflow.
    - Optimized model latency by 40% using ONNX runtime.
    """

    sample_jd = """
    Job Title: Machine Learning Engineer
    Experience: 3+ years
    Education: Bachelor's in CS or related STEM field.
    
    Mandatory Requirements:
    - Proven experience with Python, PyTorch, and Machine Learning.
    - Knowledge of Docker and Git.
    - Minimum 3 years industry experience.
    """

    print("Testing predict() function:")
    result = predict(sample_resume, sample_jd)
    print(json.dumps(result, indent=2))
