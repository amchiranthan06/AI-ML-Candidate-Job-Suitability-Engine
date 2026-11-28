"""
Dataset Generator for Candidate-Job Suitability Assessment.
Generates a realistic, diverse, multi-domain dataset with ground truth scores,
suitability classifications, edge cases, and noise to stress-test ML models.
"""

import os
import json
import random
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from skills_taxonomy import SKILLS_TAXONOMY, DEGREE_HIERARCHY

random.seed(42)
np.random.seed(42)

JOB_TEMPLATES = [
    {
        "role": "Machine Learning Engineer",
        "domain": "AI/ML",
        "skills_pool": ["python", "machine learning", "deep learning", "pytorch", "scikit-learn", "docker", "mlops", "sql", "git"],
        "mandatory_options": [["python", "machine learning"], ["python", "pytorch"], ["python", "deep learning"]],
        "min_exp_range": [2, 5],
        "degree": "bachelor",
        "jd_template": """Job Title: {role}
Company: NextGen AI Solutions
Location: Bangalore / Hybrid
Experience Required: {min_exp}+ years
Education: Bachelor's or Master's in Computer Science, Data Science, or related field.

About the Role:
We are seeking an experienced {role} to design, train, and deploy production-grade machine learning pipelines. 
You will collaborate with cross-functional teams to solve challenging real-world problems.

Key Responsibilities:
- Build and evaluate predictive models using {core_skills}.
- Develop scalable data preprocessing and feature extraction pipelines.
- Deploy models to production environments using Docker and MLOps best practices.
- Monitor model performance, latency, and data drift post-deployment.

Mandatory Requirements:
- Proven experience with {mandatory_str}.
- Solid understanding of {extra_skills}.
- Strong problem-solving, data structures, and statistical thinking.
- At least {min_exp} years of industry experience.
"""
    },
    {
        "role": "Senior NLP Engineer",
        "domain": "AI/ML",
        "skills_pool": ["python", "natural language processing", "deep learning", "pytorch", "tensorflow", "docker", "aws", "git"],
        "mandatory_options": [["python", "natural language processing"], ["natural language processing", "pytorch"]],
        "min_exp_range": [5, 8],
        "degree": "master",
        "jd_template": """Job Title: {role}
Company: CogniText Labs
Location: Remote / Bangalore
Experience Required: {min_exp}+ years
Education: Master's or Ph.D. in CS, Computational Linguistics, or relevant STEM field.

Role Overview:
Join our research and product engineering team to build state-of-the-art conversational AI, RAG architectures, and document intelligence models.

Core Responsibilities:
- Fine-tune large language models and transformer architectures for domain-specific NLP tasks.
- Optimize inference latency, embedding retrieval, and vector search systems.
- Lead architecture design and mentor junior ML engineers.

Qualifications:
- Mandatory: Strong background in {mandatory_str}.
- Deep hands-on expertise in {core_skills}.
- Familiarity with {extra_skills} and containerized deployment.
- Minimum of {min_exp} years of hands-on experience in NLP systems.
"""
    },
    {
        "role": "Full Stack Software Engineer",
        "domain": "Software Engineering",
        "skills_pool": ["react", "node.js", "typescript", "javascript", "postgresql", "rest api", "docker", "git", "html/css"],
        "mandatory_options": [["react", "node.js"], ["typescript", "react", "rest api"]],
        "min_exp_range": [2, 4],
        "degree": "bachelor",
        "jd_template": """Job Title: {role}
Company: CloudScale Technologies
Location: Hyderabad / Hybrid
Experience Required: {min_exp}+ years
Education: B.Tech / B.E. / BCA / MCA in Computer Science or equivalent practical experience.

Job Summary:
Looking for a passionate {role} capable of delivering end-to-end web applications with modern frontend and backend tech stacks.

Responsibilities:
- Build reactive, high-performance web applications using {core_skills}.
- Design clean RESTful APIs and integrate with relational databases like {extra_skills}.
- Write clean, maintainable, and unit-tested code.
- Participate in Agile ceremonies, code reviews, and continuous delivery.

Mandatory Skills:
- Demonstrated mastery in {mandatory_str}.
- Practical experience in building scalable REST APIs and modern UI components.
- Minimum {min_exp} years working on production web applications.
"""
    },
    {
        "role": "Cloud DevOps & SRE Engineer",
        "domain": "DevOps",
        "skills_pool": ["aws", "docker", "kubernetes", "terraform", "ci/cd", "linux", "monitoring", "git", "python"],
        "mandatory_options": [["docker", "kubernetes", "aws"], ["terraform", "ci/cd", "linux"]],
        "min_exp_range": [3, 6],
        "degree": "bachelor",
        "jd_template": """Job Title: {role}
Company: FinServe Global
Location: Mumbai / Bangalore
Experience Required: {min_exp}+ years
Education: Bachelor's degree in IT, CS, or related discipline.

About the Position:
We need a seasoned {role} to ensure maximum uptime, resilient infrastructure, and automated delivery pipelines across multi-region cloud clusters.

Key Deliverables:
- Manage and scale infrastructure using {core_skills}.
- Implement continuous integration and automated deployments with {extra_skills}.
- Enforce strict security, observability, and cost-optimization standards.

Requirements:
- Strict requirement: Deep hands-on experience with {mandatory_str}.
- Minimum {min_exp} years of DevOps / Infrastructure experience.
- Solid understanding of Linux networking, container orchestration, and incident management.
"""
    },
    {
        "role": "Data Engineer",
        "domain": "Data Engineering",
        "skills_pool": ["apache spark", "python", "sql", "kafka", "airflow", "snowflake", "bigquery", "etl", "docker"],
        "mandatory_options": [["sql", "python", "apache spark"], ["etl", "airflow", "sql"]],
        "min_exp_range": [3, 6],
        "degree": "bachelor",
        "jd_template": """Job Title: {role}
Company: DataVanguard Analytics
Location: Pune / Remote
Experience Required: {min_exp}+ years
Education: B.Tech / B.S. in Computer Science, Information Systems, or Statistics.

Position Summary:
Build the backbone of our enterprise analytical data warehouse. You will develop reliable batch and real-time streaming data pipelines processing petabytes of data.

What You'll Do:
- Construct robust ETL/ELT pipelines using {core_skills}.
- Orchestrate workflows using {extra_skills} and ensure high data quality.
- Optimize query performance, partitioning, and schema design.

Must-Have Requirements:
- Strong proficiency in {mandatory_str}.
- Minimum {min_exp} years working in enterprise data engineering.
- Excellent database fundamentals and SQL optimization skills.
"""
    },
    {
        "role": "Cybersecurity & InfoSec Analyst",
        "domain": "Security",
        "skills_pool": ["cybersecurity", "linux", "python", "git", "rest api"],
        "mandatory_options": [["cybersecurity", "linux"]],
        "min_exp_range": [2, 5],
        "degree": "bachelor",
        "jd_template": """Job Title: {role}
Company: SecureMatrix Defense
Location: Delhi / Gurgaon
Experience Required: {min_exp}+ years
Education: B.Tech or equivalent in Cyber Security, Information Technology, or CS.

Responsibilities:
- Conduct vulnerability assessments, penetration testing, and security audits.
- Monitor security events, configure SIEM alerts, and respond to incidents.
- Collaborate with engineering teams to ensure secure SDLC and OWASP compliance.

Requirements:
- Must have verified expertise in {mandatory_str}.
- Working knowledge of {core_skills}.
- Minimum {min_exp} years experience in security operations or ethical hacking.
"""
    },
    {
        "role": "Associate Product Manager",
        "domain": "Product",
        "skills_pool": ["product management", "agile", "sql", "git"],
        "mandatory_options": [["product management", "agile"]],
        "min_exp_range": [1, 3],
        "degree": "bachelor",
        "jd_template": """Job Title: {role}
Company: Apex Digital Products
Location: Bangalore
Experience Required: {min_exp}+ years
Education: Bachelor's degree (Engineering or Business preferred).

Role:
Drive product roadmap execution, author comprehensive user stories, and track product metrics through quantitative analytics.

Requirements:
- Strong grasp of {mandatory_str}.
- Ability to query data using {core_skills}.
- Excellent stakeholder communication and user empathy.
- {min_exp}+ years experience in tech product environments.
"""
    }
]

RESUME_TEMPLATES = [
    # High Match / Experienced
    """Candidate Name: {name}
Email: {email} | Phone: +91-{phone}
LinkedIn: linkedin.com/in/{linkedin} | GitHub: github.com/{github}

PROFESSIONAL SUMMARY:
Results-driven software professional with {exp_years} years of progressive experience specializing in {headline_domain}. 
Demonstrated success in architecting, developing, and deploying robust applications and scalable systems using {skills_str}. 
Passionate about engineering excellence, clean code, and continuous learning.

EDUCATION:
{degree_str} in Computer Science and Engineering
{university}, Graduated: {grad_year}

WORK EXPERIENCE:
Senior Software Specialist | {company_1} | {start_yr_1} - Present ({exp_recent} years)
- Spearheaded development of core microservices and data pipelines utilizing {skills_subset_1}.
- Improved system throughput by 35% and reduced latency by 45% across distributed services.
- Mentored junior engineers, established automated CI/CD checks, and optimized database queries.

Software Engineer | {company_2} | {start_yr_2} - {start_yr_1} ({exp_prev} years)
- Collaborated in an Agile squad to build user-facing products and REST APIs using {skills_subset_2}.
- Integrated third-party APIs and monitored production systems with telemetry dashboards.
- Authored automated unit and integration tests achieving 90%+ code coverage.

TECHNICAL SKILLS:
- Languages & Core: {skills_lang}
- Frameworks & Tools: {skills_frameworks}
- Databases & Infrastructure: {skills_infra}

KEY PROJECTS:
1. Enterprise Platform Scaler: Built automated pipeline processing 2M daily events using {skills_proj_1}.
2. Distributed Analytics Dashboard: Implemented high-performance dashboard with {skills_proj_2}.
""",

    # Fresher / Entry Level
    """{name}
Contact: {email} | +91 {phone}
Portfolio: {github}.dev | GitHub: github.com/{github}

CAREER OBJECTIVE:
Motivated Computer Science graduate ({grad_year}) eager to contribute technical skills in {headline_domain}. 
Hands-on internship experience and academic project development in {skills_str}.

EDUCATION:
{degree_str} in Computer Science
{university}, CGPA: 8.8/10 ({grad_year})

INTERNSHIP & EXPERIENCE:
Software Engineering Intern | {company_1} | Jan {grad_year} - Jun {grad_year} ({exp_years} years)
- Developed and tested modules using {skills_subset_1} under senior engineer guidance.
- Implemented automated scripts that reduced manual testing time by 20 hours per sprint.
- Participated in daily standups, code reviews, and sprint retrospectives.

ACADEMIC PROJECTS:
- Project Alpha: Developed an end-to-end {headline_domain} application using {skills_proj_1}.
- Project Beta: Designed modular microservice integrating {skills_proj_2} with relational storage.

TECHNICAL PROFICIENCIES:
Languages & Tools: {skills_str}
Coursework: Data Structures, Algorithms, Database Systems, Computer Networks, Operating Systems.
""",

    # Career Switcher / Adjacent
    """{name} - Profile Summary
Email: {email} | Mobile: +91 {phone}

SUMMARY:
Analytical professional with {exp_years} years of quantitative background transitioning into {headline_domain}.
Equipped with strong foundational skills in {skills_str}, problem solving, and analytical data modeling.

PROFESSIONAL EXPERIENCE:
Quantitative Operations Analyst | {company_1} | {start_yr_1} - Present ({exp_years} years)
- Extracted and analyzed business data using SQL and Python.
- Built automated reporting workflows using {skills_subset_1}.
- Collaborated with engineering teams to bridge data requirements and business logic.

UPSKILLING & CERTIFICATIONS:
- Advanced Professional Certificate in {headline_domain} ({skills_subset_2})
- Full Stack & System Development Bootcamp

EDUCATION:
{degree_str} in Mechanical Engineering
{university}, {grad_year}

CORE SKILLS:
{skills_str}
"""
]

NAMES = ["Arjun Sharma", "Pooja Patel", "Rohan Mehta", "Ananya Rao", "Siddharth Verma", 
         "Neha Kulkarni", "Vikram Malhotra", "Sneha Nair", "Aditya Joshi", "Kavita Reddy",
         "Rahul Deshmukh", "Priya Iyer", "Manish Gupta", "Divya Menon", "Gaurav Sen"]

UNIVERSITIES = ["IIT Madras", "BITS Pilani", "NIT Trichy", "IIIT Hyderabad", "Delhi Technological University",
               "Anna University", "RV College of Engineering", "Manipal Institute of Technology", "VIT Vellore"]

COMPANIES = ["Infosys", "Wipro", "TCS", "Accenture", "Zoho", "Swiggy", "Razorpay", "Flipkart", "Oracle", "Cisco"]


def generate_candidate_profile(job_meta: dict, match_tier: str, edge_case: str = None) -> dict:
    """Generates a candidate profile tailored for specific match tier or edge case."""
    name = random.choice(NAMES)
    first = name.split()[0].lower()
    email = f"{first}.{random.randint(10,999)}@example.com"
    phone = f"98{random.randint(10000000, 99999999)}"
    github = f"{first}{random.randint(10,99)}"
    linkedin = f"{first}-{random.randint(100,999)}"
    university = random.choice(UNIVERSITIES)
    grad_year = 2026 - random.randint(1, 12)
    
    job_skills_pool = job_meta["skills_pool"]
    mandatory_choice = random.choice(job_meta["mandatory_options"])
    min_exp = random.randint(job_meta["min_exp_range"][0], job_meta["min_exp_range"][1])
    
    # Defaults
    degree = "bachelor"
    candidate_skills = []
    exp_years = 0.0
    rationale = ""
    suitability = ""
    score = 0.0
    
    if edge_case == "keyword_stuffer":
        # Candidate lists huge pool of buzzwords, but exp is 0.5 or unrelated, no depth
        exp_years = 0.5
        degree = "bachelor"
        # 25+ skills dumped
        candidate_skills = list(set(job_skills_pool + ["react", "docker", "kubernetes", "sql", "c++", "cybersecurity", "spark", "product management"]))
        suitability = "Partially Suitable"
        score = random.uniform(46.0, 56.0)
        rationale = "Candidate exhibits keyword stuffing: vast array of buzzwords with shallow duration (0.5 years) and lack of documented production experience."
        
    elif edge_case == "overqualified_senior":
        # 14+ years experience, PhD or Master, applying for junior role
        exp_years = random.uniform(13.0, 16.0)
        degree = "phd"
        candidate_skills = list(set(mandatory_choice + random.sample(job_skills_pool, min(5, len(job_skills_pool)))))
        suitability = "Suitable" # Technically suitable on capability, but flagged for overqualification risk
        score = random.uniform(82.0, 90.0)
        rationale = "Candidate possesses exceptional skill mastery and deep experience (14+ yrs vs junior requirement). High capability match with potential retention or role over-qualification consideration."

    elif edge_case == "career_switcher":
        # Transitioning with 4 years past experience, but only 1 year in new field with 60% skills
        exp_years = random.uniform(3.5, 6.0)
        degree = "bachelor"
        candidate_skills = list(set(mandatory_choice[:1] + random.sample(job_skills_pool, 2) + ["sql", "git"]))
        suitability = "Partially Suitable"
        score = random.uniform(50.0, 65.0)
        rationale = "Career switcher with strong general analytical experience, possessing fundamental core skills but lacking secondary stack maturity."

    elif edge_case == "unseen_synonyms":
        # Candidate has skills but described in non-canonical synonyms ("k8s", "py", "reactjs", "tf", "aws ec2")
        exp_years = float(min_exp + random.randint(1, 3))
        degree = "bachelor"
        candidate_skills = list(set(mandatory_choice + random.sample(job_skills_pool, 3)))
        suitability = "Suitable"
        score = random.uniform(85.0, 95.0)
        rationale = "Candidate meets mandatory qualifications and experience requirements using synonymous and colloquial industry terminology."

    elif edge_case == "missing_info":
        # Candidate didn't state explicit graduation year or total years explicitly in summary
        exp_years = -1.0 # Unspecified
        degree = "bachelor"
        candidate_skills = list(set(mandatory_choice + random.sample(job_skills_pool, 2)))
        suitability = "Partially Suitable"
        score = random.uniform(52.0, 64.0)
        rationale = "Resume lacks explicit timeline / total years statement, although listed competencies align with core requirements."

    elif match_tier == "high":
        # Suitable: meets or exceeds exp, has all mandatory skills, has 75%+ of skills pool
        exp_years = float(min_exp + random.randint(0, 4))
        degree = random.choice(["bachelor", "master"])
        candidate_skills = list(set(mandatory_choice + random.sample(job_skills_pool, min(len(job_skills_pool), len(mandatory_choice) + 4))))
        suitability = "Suitable"
        score = random.uniform(78.0, 96.0)
        rationale = f"Strong match: candidate possesses {len(candidate_skills)} relevant skills including all mandatory requirements, with {exp_years:.1f} years experience exceeding requirement ({min_exp} yrs)."

    elif match_tier == "partial":
        # Partially Suitable: missing 1 mandatory skill OR exp is 60-80% of required OR missing half secondary skills
        is_exp_short = random.random() < 0.5
        if is_exp_short:
            exp_years = max(0.5, float(min_exp - random.uniform(1.0, 2.0)))
            candidate_skills = list(set(mandatory_choice + random.sample(job_skills_pool, 2)))
            rationale = f"Partial match: candidate has mandatory skills but experience ({exp_years:.1f} yrs) is below requested minimum ({min_exp} yrs)."
        else:
            exp_years = float(min_exp + random.randint(0, 2))
            # Missing one mandatory skill
            candidate_skills = [s for s in mandatory_choice[1:]] + random.sample(job_skills_pool, 2)
            rationale = f"Partial match: candidate has {exp_years:.1f} yrs experience but lacks critical mandatory requirement ({mandatory_choice[0]})."
        degree = "bachelor"
        suitability = "Partially Suitable"
        score = random.uniform(48.0, 72.0)

    else:
        # Unsuitable: candidate from different domain, missing mandatory skills, exp irrelevant
        exp_years = float(random.randint(0, 4))
        degree = random.choice(["bachelor", "high school", "diploma"])
        unrelated_skills = ["sales", "marketing", "accounting", "tally", "customer support", "inventory management", "cold calling"]
        candidate_skills = random.sample(unrelated_skills, 3) + (random.sample(job_skills_pool, 1) if random.random() < 0.3 else [])
        suitability = "Unsuitable"
        score = random.uniform(8.0, 40.0)
        rationale = f"Unsuitable: Candidate background has severe mismatch with core competencies. Missing all key requirements for {job_meta['role']}."

    # Render Resume Text
    if edge_case == "unseen_synonyms":
        # substitute synonyms
        syn_map = {"kubernetes": "k8s", "python": "py", "react": "react.js", "tensorflow": "tf / keras", "aws": "aws ec2 & s3", "natural language processing": "nlp & llm"}
        rendered_skills = [syn_map.get(s, s) for s in candidate_skills]
    else:
        rendered_skills = candidate_skills.copy()

    skills_str = ", ".join(rendered_skills)
    skills_subset_1 = ", ".join(rendered_skills[:max(1, len(rendered_skills)//2)])
    skills_subset_2 = ", ".join(rendered_skills[max(1, len(rendered_skills)//2):]) if len(rendered_skills) > 1 else skills_subset_1
    
    comp1 = random.choice(COMPANIES)
    comp2 = random.choice([c for c in COMPANIES if c != comp1])
    
    if exp_years == -1.0:
        exp_str = "unspecified"
        r_exp_years = 2.0
    else:
        exp_str = f"{exp_years:.1f}"
        r_exp_years = max(0.5, exp_years)

    recent_exp = round(r_exp_years * 0.6, 1)
    prev_exp = round(max(0.5, r_exp_years - recent_exp), 1)
    start_1 = 2026 - int(recent_exp)
    start_2 = start_1 - int(prev_exp)
    grad_yr_val = 2026 - int(r_exp_years) - 1

    deg_label = "B.Tech" if degree == "bachelor" else ("M.Tech / M.S." if degree == "master" else ("Ph.D." if degree == "phd" else "Diploma"))
    
    if r_exp_years <= 1.0 and edge_case != "keyword_stuffer":
        resume_text = RESUME_TEMPLATES[1].format(
            name=name, email=email, phone=phone, github=github,
            headline_domain=job_meta["domain"], skills_str=skills_str,
            degree_str=deg_label, university=university, grad_year=grad_yr_val,
            company_1=comp1, exp_years=f"{r_exp_years:.1f}",
            skills_subset_1=skills_subset_1, skills_proj_1=skills_subset_1,
            skills_proj_2=skills_subset_2
        )
    elif edge_case == "career_switcher":
        resume_text = RESUME_TEMPLATES[2].format(
            name=name, email=email, phone=phone, headline_domain=job_meta["domain"],
            skills_str=skills_str, company_1=comp1, start_yr_1=start_1,
            exp_years=f"{r_exp_years:.1f}", skills_subset_1=skills_subset_1,
            skills_subset_2=skills_subset_2, degree_str=deg_label,
            university=university, grad_year=grad_yr_val
        )
    else:
        resume_text = RESUME_TEMPLATES[0].format(
            name=name, email=email, phone=phone, linkedin=linkedin, github=github,
            exp_years=exp_str if exp_years != -1.0 else "several",
            headline_domain=job_meta["domain"], skills_str=skills_str,
            degree_str=deg_label, university=university, grad_year=grad_yr_val if exp_years != -1.0 else "N/A",
            company_1=comp1, start_yr_1=start_1, exp_recent=recent_exp,
            skills_subset_1=skills_subset_1, company_2=comp2, start_yr_2=start_2,
            exp_prev=prev_exp, skills_subset_2=skills_subset_2,
            skills_lang=", ".join(rendered_skills[:2]),
            skills_frameworks=", ".join(rendered_skills[2:4]) if len(rendered_skills) > 2 else "Git, Linux",
            skills_infra=", ".join(rendered_skills[4:]) if len(rendered_skills) > 4 else "Docker, CI/CD",
            skills_proj_1=skills_subset_1, skills_proj_2=skills_subset_2
        )

    # Job Description generation
    core_skills_sample = random.sample(job_skills_pool, min(3, len(job_skills_pool)))
    extra_skills_sample = random.sample([s for s in job_skills_pool if s not in core_skills_sample], min(2, len(job_skills_pool) - len(core_skills_sample)))
    
    jd_text = job_meta["jd_template"].format(
        role=job_meta["role"],
        min_exp=min_exp,
        core_skills=", ".join(core_skills_sample),
        mandatory_str=", ".join(mandatory_choice),
        extra_skills=", ".join(extra_skills_sample)
    )

    return {
        "job_role": job_meta["role"],
        "job_domain": job_meta["domain"],
        "job_description": jd_text,
        "required_skills": job_skills_pool,
        "mandatory_skills": mandatory_choice,
        "min_experience": min_exp,
        "required_education": job_meta["degree"],
        "resume_text": resume_text,
        "candidate_skills": candidate_skills,
        "candidate_experience": exp_years,
        "candidate_education": degree,
        "edge_case_type": edge_case or "standard",
        "ground_truth_score": round(float(score), 2),
        "ground_truth_suitability": suitability,
        "rationale": rationale
    }


def generate_full_dataset(num_samples: int = 1200) -> pd.DataFrame:
    """Generates a full dataset distributed across match tiers and edge cases."""
    records = []
    
    # 35% High match, 35% Partial match, 20% Unsuitable, 10% Special edge cases
    counts = {
        "high": int(num_samples * 0.35),
        "partial": int(num_samples * 0.35),
        "unsuitable": int(num_samples * 0.20),
        "edge_cases": int(num_samples * 0.10)
    }
    
    edge_types = [
        "keyword_stuffer",
        "overqualified_senior",
        "career_switcher",
        "unseen_synonyms",
        "missing_info"
    ]
    
    sample_id = 1
    # Standard tiers
    for tier in ["high", "partial", "unsuitable"]:
        for _ in range(counts[tier]):
            job_meta = random.choice(JOB_TEMPLATES)
            rec = generate_candidate_profile(job_meta, match_tier=tier)
            rec["id"] = f"CP-{sample_id:05d}"
            sample_id += 1
            records.append(rec)
            
    # Edge cases
    for _ in range(counts["edge_cases"]):
        job_meta = random.choice(JOB_TEMPLATES)
        edge = random.choice(edge_types)
        rec = generate_candidate_profile(job_meta, match_tier="edge", edge_case=edge)
        rec["id"] = f"CP-{sample_id:05d}"
        sample_id += 1
        records.append(rec)
        
    random.shuffle(records)
    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    print("Generating synthetic benchmark dataset for CampusPe...")
    df = generate_full_dataset(num_samples=1200)
    
    # Train / Test split (80/20) stratified by ground_truth_suitability
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["ground_truth_suitability"]
    )
    
    # Save files
    raw_path = os.path.join("data", "raw_dataset.json")
    train_path = os.path.join("data", "train.csv")
    test_path = os.path.join("data", "test.csv")
    
    df.to_json(raw_path, orient="records", indent=2)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Generated {len(df)} total pairs.")
    print(f"Train samples: {len(train_df)}, Test samples: {len(test_df)}")
    print("\nClass distribution:")
    print(df["ground_truth_suitability"].value_counts(normalize=True).round(3))
    print("\nEdge case distribution:")
    print(df["edge_case_type"].value_counts())
    print("\nScore summary by suitability:")
    print(df.groupby("ground_truth_suitability")["ground_truth_score"].describe().round(2))
