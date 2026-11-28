"""
Feature Engineering Pipeline for Candidate-Job Suitability.
Combines TF-IDF semantic similarities, character subword representations,
LSA dense embeddings, taxonomic skill metrics, experience deltas, and penalty factors.
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from preprocessor import (
    clean_text, extract_skills_from_text, extract_experience_years,
    extract_education_level, extract_job_mandatory_skills
)

FEATURE_NAMES = [
    "tfidf_word_sim",
    "tfidf_char_sim",
    "svd_semantic_sim",
    "skill_jaccard",
    "skill_recall",
    "skill_precision",
    "mandatory_coverage",
    "missing_mandatory_count",
    "candidate_exp",
    "required_exp",
    "exp_delta",
    "exp_deficit",
    "exp_surplus",
    "is_exp_missing",
    "candidate_degree_level",
    "required_degree_level",
    "degree_gap",
    "meets_education",
    "stuffer_penalty_flag",
    "skill_exp_interaction"
]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Computes cosine similarity between two 1D or row vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b.T) / (norm_a * norm_b))


class FeaturePipeline:
    """
    Fits text vectorizers on training text strictly to prevent data leakage,
    and transforms raw (resume, job_description) pairs into rich feature matrices.
    """
    def __init__(self, n_components_svd: int = 30):
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=4000,
            sublinear_tf=True
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=3000,
            sublinear_tf=True
        )
        self.svd = TruncatedSVD(n_components=n_components_svd, random_state=42)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, resumes: List[str], job_descriptions: List[str]):
        """Fits vocabulary and SVD on the training corpus only."""
        corpus = [clean_text(r) for r in resumes] + [clean_text(jd) for jd in job_descriptions]
        print(f"Fitting TF-IDF word vectorizer on {len(corpus)} documents...")
        word_tfidf = self.word_vectorizer.fit_transform(corpus)
        
        print("Fitting TF-IDF character n-gram vectorizer...")
        self.char_vectorizer.fit(corpus)
        
        print(f"Fitting TruncatedSVD ({self.svd.n_components} components)...")
        self.svd.fit(word_tfidf)
        
        self.is_fitted = True
        return self

    def extract_pair_features(self, resume_text: str, jd_text: str) -> Dict[str, float]:
        """Extracts engineered features for a single resume-JD pair."""
        cleaned_resume = clean_text(resume_text)
        cleaned_jd = clean_text(jd_text)
        
        # 1. Text Similarity Features
        res_word_vec = self.word_vectorizer.transform([cleaned_resume]).toarray()[0]
        jd_word_vec = self.word_vectorizer.transform([cleaned_jd]).toarray()[0]
        tfidf_word_sim = cosine_sim(res_word_vec, jd_word_vec)

        res_char_vec = self.char_vectorizer.transform([cleaned_resume]).toarray()[0]
        jd_char_vec = self.char_vectorizer.transform([cleaned_jd]).toarray()[0]
        tfidf_char_sim = cosine_sim(res_char_vec, jd_char_vec)

        res_svd = self.svd.transform([res_word_vec])[0]
        jd_svd = self.svd.transform([jd_word_vec])[0]
        svd_semantic_sim = cosine_sim(res_svd, jd_svd)

        # 2. Skill Extraction & Overlap
        resume_skills = extract_skills_from_text(cleaned_resume)
        jd_skills = extract_skills_from_text(cleaned_jd)
        jd_mandatory = extract_job_mandatory_skills(cleaned_jd, jd_skills)

        matched_skills = resume_skills.intersection(jd_skills)
        union_skills = resume_skills.union(jd_skills)

        skill_jaccard = len(matched_skills) / max(1, len(union_skills))
        skill_recall = len(matched_skills) / max(1, len(jd_skills))
        skill_precision = len(matched_skills) / max(1, len(resume_skills))

        # Mandatory requirements
        matched_mandatory = resume_skills.intersection(jd_mandatory)
        missing_mandatory = jd_mandatory - resume_skills
        mandatory_coverage = len(matched_mandatory) / max(1, len(jd_mandatory))
        missing_mandatory_count = float(len(missing_mandatory))

        # 3. Experience & Qualification Extraction
        cand_exp = extract_experience_years(cleaned_resume)
        is_exp_missing = 1.0 if cand_exp < 0 else 0.0
        # If missing, treat as neutral mid-value 2.0 for numerical calculation but keep flag
        effective_cand_exp = 2.0 if is_exp_missing else cand_exp

        req_exp = extract_experience_years(cleaned_jd)
        if req_exp < 0:
            req_exp = 2.0  # default typical requirement

        exp_delta = effective_cand_exp - req_exp
        exp_deficit = max(0.0, req_exp - effective_cand_exp)
        exp_surplus = max(0.0, effective_cand_exp - req_exp)

        # Education
        _, cand_deg_lvl = extract_education_level(cleaned_resume)
        _, req_deg_lvl = extract_education_level(cleaned_jd)
        degree_gap = float(cand_deg_lvl - req_deg_lvl)
        meets_education = 1.0 if cand_deg_lvl >= req_deg_lvl else 0.0

        # Keyword Stuffer penalty flag
        stuffer_penalty_flag = 1.0 if (len(resume_skills) >= 15 and effective_cand_exp <= 1.0) else 0.0

        # Interaction feature
        skill_exp_interaction = skill_recall * (1.0 / (1.0 + exp_deficit))

        features = {
            "tfidf_word_sim": tfidf_word_sim,
            "tfidf_char_sim": tfidf_char_sim,
            "svd_semantic_sim": svd_semantic_sim,
            "skill_jaccard": skill_jaccard,
            "skill_recall": skill_recall,
            "skill_precision": skill_precision,
            "mandatory_coverage": mandatory_coverage,
            "missing_mandatory_count": missing_mandatory_count,
            "candidate_exp": effective_cand_exp,
            "required_exp": req_exp,
            "exp_delta": exp_delta,
            "exp_deficit": exp_deficit,
            "exp_surplus": exp_surplus,
            "is_exp_missing": is_exp_missing,
            "candidate_degree_level": float(cand_deg_lvl),
            "required_degree_level": float(req_deg_lvl),
            "degree_gap": degree_gap,
            "meets_education": meets_education,
            "stuffer_penalty_flag": stuffer_penalty_flag,
            "skill_exp_interaction": skill_exp_interaction,
            # Metadata for explainability
            "_matched_skills": sorted(list(matched_skills)),
            "_missing_mandatory": sorted(list(missing_mandatory)),
            "_cand_exp_raw": cand_exp,
            "_req_exp_raw": req_exp,
            "_cand_deg_lvl": cand_deg_lvl,
            "_req_deg_lvl": req_deg_lvl
        }
        return features

    def transform_dataframe(self, df: pd.DataFrame, fit_scaler: bool = False) -> Tuple[np.ndarray, List[Dict]]:
        """Transforms a dataframe of resume & job descriptions into feature matrix X."""
        all_features = []
        meta_info = []

        for _, row in df.iterrows():
            f_dict = self.extract_pair_features(row["resume_text"], row["job_description"])
            row_vec = [f_dict[col] for col in FEATURE_NAMES]
            all_features.append(row_vec)
            meta_info.append({k: f_dict[k] for k in f_dict if k.startswith("_")})

        X = np.array(all_features, dtype=np.float32)

        if fit_scaler:
            print("Fitting standard scaler on engineered features...")
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)

        return X_scaled, meta_info

    def save(self, filepath: str):
        """Saves pipeline state to disk."""
        joblib.dump(self, filepath)
        print(f"Feature pipeline saved to {filepath}")

    @staticmethod
    def load(filepath: str) -> "FeaturePipeline":
        """Loads fitted pipeline from disk."""
        return joblib.load(filepath)
