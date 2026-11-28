"""
Skills Taxonomy and Normalization Mapping.
Maps skill aliases, abbreviations, and variants to canonical skill representations across tech and business domains.
"""

SKILLS_TAXONOMY = {
    # Programming Languages
    "python": ["python", "py", "python3"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "java": ["java", "core java", "j2ee"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", "c sharp", ".net"],
    "go": ["go", "golang"],
    "rust": ["rust"],
    "r": ["r language", "r programming"],
    "sql": ["sql", "structured query language", "t-sql", "pl/sql"],

    # AI / Machine Learning & Data Science
    "machine learning": ["machine learning", "ml", "statistical learning", "scikit-learn", "sklearn"],
    "deep learning": ["deep learning", "neural networks", "dl", "ann", "cnn", "rnn", "lstm"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "tf", "keras"],
    "natural language processing": ["natural language processing", "nlp", "llm", "large language models", "transformers", "huggingface", "bert", "gpt", "rag"],
    "computer vision": ["computer vision", "cv", "opencv", "yolo", "image processing", "object detection"],
    "data science": ["data science", "data mining", "exploratory data analysis", "eda"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scipy": ["scipy"],
    "statistics": ["statistics", "probability", "hypothesis testing", "ab testing", "a/b testing", "bayesian"],
    "mlops": ["mlops", "model deployment", "mlflow", "kubeflow", "wandb", "triton", "model monitoring"],

    # Data Engineering & Databases
    "apache spark": ["spark", "pyspark", "apache spark"],
    "kafka": ["kafka", "apache kafka"],
    "airflow": ["airflow", "apache airflow"],
    "snowflake": ["snowflake"],
    "dbt": ["dbt"],
    "bigquery": ["bigquery", "google bigquery"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo", "nosql"],
    "redis": ["redis", "in-memory cache"],
    "elasticsearch": ["elasticsearch", "elastic search", "opensearch"],
    "etl": ["etl", "elt", "data pipeline", "data warehousing"],

    # Cloud & DevOps
    "docker": ["docker", "containerization", "containers"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services", "ec2", "s3", "lambda", "ecs", "eks"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "terraform": ["terraform", "iac", "infrastructure as code"],
    "ci/cd": ["ci/cd", "continuous integration", "continuous deployment", "jenkins", "github actions", "gitlab ci"],
    "linux": ["linux", "unix", "bash", "shell scripting"],
    "monitoring": ["prometheus", "grafana", "datadog", "new relic", "monitoring", "observability"],

    # Web & Backend
    "react": ["react", "react.js", "reactjs"],
    "next.js": ["next.js", "nextjs"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vue.js", "vuejs"],
    "node.js": ["node.js", "nodejs", "node"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "django": ["django", "django rest framework", "drf"],
    "spring boot": ["spring boot", "spring", "spring mvc"],
    "rest api": ["rest", "restful api", "rest api", "graphql", "microservices", "api design"],
    "html/css": ["html", "html5", "css", "css3", "tailwind", "tailwind css", "bootstrap", "sass"],

    # Product & Management & Core CS
    "git": ["git", "github", "gitlab", "version control"],
    "agile": ["agile", "scrum", "kanban", "sprint planning", "jira"],
    "data structures": ["data structures", "algorithms", "dsa", "leetcode"],
    "system design": ["system design", "distributed systems", "high availability", "scalability", "load balancing"],
    "product management": ["product management", "product strategy", "user stories", "roadmapping", "product analytics"],
    "cybersecurity": ["cybersecurity", "information security", "penetration testing", "pen testing", "owasp", "siem", "soc"],
}

# Reverse lookup dictionary for fast matching
CANONICAL_SKILL_LOOKUP = {}
for canonical, variants in SKILLS_TAXONOMY.items():
    for v in variants:
        CANONICAL_SKILL_LOOKUP[v.lower()] = canonical

DEGREE_HIERARCHY = {
    "phd": 4,
    "doctorate": 4,
    "ph.d": 4,
    "master": 3,
    "m.tech": 3,
    "m.s": 3,
    "ms": 3,
    "mca": 3,
    "m.sc": 3,
    "mba": 3,
    "bachelor": 2,
    "b.tech": 2,
    "b.e": 2,
    "b.s": 2,
    "bs": 2,
    "bca": 2,
    "b.sc": 2,
    "diploma": 1,
    "high school": 0,
    "none": 0
}
