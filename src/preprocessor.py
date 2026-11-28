"""
NLP Preprocessing and Unstructured Information Extraction Module.
Handles text cleaning, canonical skill extraction, experience detection,
degree parsing, and mandatory requirement detection from unstructured text.
"""

import re
import datetime
from typing import List, Dict, Set, Tuple, Optional
from skills_taxonomy import SKILLS_TAXONOMY, CANONICAL_SKILL_LOOKUP, DEGREE_HIERARCHY

# Sort variants by descending length so multi-word phrases match before single words
SORTED_SKILL_VARIANTS = sorted(CANONICAL_SKILL_LOOKUP.keys(), key=lambda x: len(x), reverse=True)


def clean_text(text: str) -> str:
    """Cleans unstructured resume or job description text."""
    if not isinstance(text, str):
        return ""
    # Normalize unicode spaces and dashes
    text = re.sub(r'[\r\n\t]+', ' ', text)
    text = re.sub(r'[\u2013\u2014]', '-', text)
    # Retain technical characters like +, #, ., / for tech tokens (c++, c#, .net, node.js)
    text = re.sub(r'[^\w\s\+\#\.\/\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_skills_from_text(text: str) -> Set[str]:
    """
    Extracts canonical skills from raw text using boundary-aware regex
    and taxonomic alias mapping.
    """
    lowered = f" {text.lower()} "
    extracted_canonical = set()
    
    for variant in SORTED_SKILL_VARIANTS:
        # Boundary matching with escapes
        escaped = re.escape(variant)
        # Ensure we don't match substrings inside other words
        pattern = rf'(?:^|[\s,;:\(\)\[\]\/\-\|]){escaped}(?:[\s,;:\(\)\[\]\/\-\|]|$)'
        if re.search(pattern, lowered):
            canonical = CANONICAL_SKILL_LOOKUP[variant]
            extracted_canonical.add(canonical)
            
    return extracted_canonical


def extract_experience_years(text: str) -> float:
    """
    Parses years of experience from text using multiple regex strategies:
    1. Explicit stated experience statements (e.g. '5+ years of experience', '3.5 yrs exp')
    2. Date range timeline calculations (e.g. '2019 - Present', '2018 - 2022')
    Returns:
        float: total estimated years of experience, or -1.0 if not found / unspecified.
    """
    lowered = text.lower()
    
    # Strategy 1: Explicit mentions (e.g. "5+ years of experience", "3 yrs exp")
    explicit_pattern = r'(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)(?:\s*of)?\s*(?:progressive\s*)?(?:hands-on\s*)?(?:industry\s*)?(?:experience|exp)'
    explicit_matches = re.findall(explicit_pattern, lowered)
    if explicit_matches:
        try:
            vals = [float(m) for m in explicit_matches]
            # Take the max realistic single stated tenure
            valid_vals = [v for v in vals if 0.0 <= v <= 35.0]
            if valid_vals:
                return round(max(valid_vals), 1)
        except ValueError:
            pass

    # Strategy 2: Date ranges (e.g. "2019 - 2023", "2021 - Present")
    current_year = 2026
    date_pattern = r'(20\d\d|19\d\d)\s*[-–to]+\s*(present|current|20\d\d|19\d\d)'
    date_matches = re.findall(date_pattern, lowered)
    
    if date_matches:
        total_months = 0
        intervals = []
        for start_str, end_str in date_matches:
            try:
                start_yr = int(start_str)
                end_yr = current_year if end_str in ['present', 'current'] else int(end_str)
                if 1980 <= start_yr <= current_year and start_yr <= end_yr <= current_year:
                    intervals.append((start_yr, end_yr))
            except ValueError:
                continue
                
        if intervals:
            # Merge overlapping intervals
            intervals.sort(key=lambda x: x[0])
            merged = [intervals[0]]
            for current in intervals[1:]:
                prev_start, prev_end = merged[-1]
                if current[0] <= prev_end:
                    merged[-1] = (prev_start, max(prev_end, current[1]))
                else:
                    merged.append(current)
            total_years = sum(end - start for start, end in merged)
            return round(float(total_years), 1)

    # Strategy 3: Check for explicit internship / fresher phrases
    if any(k in lowered for k in ["fresher", "intern", "recent graduate", "entry level", "student"]):
        return 0.5

    # If completely unspecified
    return -1.0


def extract_education_level(text: str) -> Tuple[str, int]:
    """
    Identifies candidate or job required degree level.
    Returns:
        Tuple[str, int]: (canonical degree label, hierarchy score 0-4)
    """
    lowered = text.lower()
    
    # Check hierarchy from top to bottom
    if any(k in lowered for k in ["ph.d", "phd", "doctorate"]):
        return ("phd", 4)
    if any(k in lowered for k in ["master", "m.tech", "m.s", "ms in", "mca", "m.sc", "mba"]):
        return ("master", 3)
    if any(k in lowered for k in ["bachelor", "b.tech", "b.e", "b.s", "bca", "b.sc", "undergraduate"]):
        return ("bachelor", 2)
    if any(k in lowered for k in ["diploma", "associate"]):
        return ("diploma", 1)
        
    return ("none", 0)


def extract_job_mandatory_skills(jd_text: str, all_skills: Set[str]) -> Set[str]:
    """
    Detects mandatory / non-negotiable skills from Job Description text by inspecting
    sections with keywords like 'Mandatory', 'Must Have', 'Strict Requirement', 'Required'.
    """
    lowered = jd_text.lower()
    mandatory_skills = set()
    
    # Look for mandatory sections
    patterns = [
        r'(?:mandatory|must[\s\-]have|strict requirement|required skills?|prerequisites?)(?:[\s\:\-]+)(.*?)(?:\n\n|\.\s+[A-Z]|$)',
        r'(?:proven experience with|mastery in|strong background in)(?:[\s\:\-]+)(.*?)(?:\n|\.|$)'
    ]
    
    for pat in patterns:
        matches = re.findall(pat, lowered, flags=re.DOTALL)
        for m in matches:
            sub_skills = extract_skills_from_text(m)
            mandatory_skills.update(sub_skills)
            
    # Filter only skills that are actually in all_skills
    if mandatory_skills:
        mandatory_skills = mandatory_skills.intersection(all_skills)
    
    # If no explicit mandatory section identified, pick top 2 core skills as mandatory
    if not mandatory_skills and all_skills:
        mandatory_skills = set(list(all_skills)[:min(2, len(all_skills))])
        
    return mandatory_skills
