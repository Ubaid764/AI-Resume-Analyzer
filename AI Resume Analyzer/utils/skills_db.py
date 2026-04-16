"""
utils/skills_db.py
------------------
Centralised database of technical and soft skills used across the
AI Resume Analyzer pipeline.

Organised into four categories:
    - PROGRAMMING_LANGUAGES
    - FRAMEWORKS_AND_TOOLS
    - DATA_AND_ML
    - SOFT_SKILLS

Each skill entry is a lowercase string to allow case-insensitive matching.

Author: AI Resume Analyzer
"""

# ---------------------------------------------------------------------------
# Technical Skills
# ---------------------------------------------------------------------------

PROGRAMMING_LANGUAGES = [
    "python", "java", "javascript", "typescript", "c", "c++", "c#", "go",
    "rust", "ruby", "php", "swift", "kotlin", "scala", "r", "matlab",
    "perl", "bash", "shell", "powershell", "sql", "plsql", "html", "css",
    "sass", "less", "dart", "lua", "haskell", "elixir", "clojure", "julia",
    "assembly", "vba", "groovy", "objective-c",
]

FRAMEWORKS_AND_TOOLS = [
    # Web / Backend
    "django", "flask", "fastapi", "spring", "spring boot", "express",
    "nestjs", "rails", "laravel", "asp.net", "next.js", "nuxt.js",
    "react", "angular", "vue", "svelte", "jquery", "bootstrap", "tailwind",
    "graphql", "rest api", "restful", "soap", "grpc",

    # Mobile
    "flutter", "react native", "android", "ios", "xamarin",

    # DevOps / Cloud / Infra
    "docker", "kubernetes", "helm", "terraform", "ansible", "jenkins",
    "github actions", "gitlab ci", "circleci", "travis ci", "aws",
    "azure", "gcp", "google cloud", "heroku", "vercel", "netlify",
    "linux", "unix", "nginx", "apache", "redis", "rabbitmq", "kafka",
    "elasticsearch", "prometheus", "grafana", "datadog", "splunk",

    # Databases
    "postgresql", "mysql", "sqlite", "mongodb", "cassandra", "dynamodb",
    "neo4j", "redis", "oracle", "mssql", "firebase", "supabase", "bigquery",

    # Version control / Collaboration
    "git", "github", "gitlab", "bitbucket", "jira", "confluence", "notion",
    "slack", "trello", "asana",

    # Testing
    "pytest", "unittest", "jest", "mocha", "selenium", "cypress",
    "playwright", "postman", "swagger",

    # Messaging / Architecture
    "microservices", "event-driven", "serverless", "celery", "airflow",
]

DATA_AND_ML = [
    # Core ML / DL
    "machine learning", "deep learning", "neural networks",
    "natural language processing", "nlp", "computer vision", "cv",
    "reinforcement learning", "transfer learning", "federated learning",

    # Frameworks
    "tensorflow", "keras", "pytorch", "scikit-learn", "sklearn",
    "xgboost", "lightgbm", "catboost", "hugging face", "transformers",
    "spacy", "nltk", "gensim", "fasttext", "openai", "langchain",
    "llama", "stable diffusion",

    # Data Engineering
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
    "spark", "pyspark", "hadoop", "hive", "dbt", "dask", "polars",
    "airflow", "prefect", "great expectations",

    # MLOps
    "mlflow", "kubeflow", "sagemaker", "vertex ai", "weights & biases",
    "wandb", "bentoml", "triton", "onnx",

    # Analytics / BI
    "tableau", "power bi", "looker", "google analytics", "mixpanel",
    "a/b testing", "hypothesis testing", "statistical analysis",
    "data visualization", "data wrangling", "feature engineering",
    "dimensionality reduction", "pca", "clustering", "classification",
    "regression", "time series", "anomaly detection",

    # LLM / AI
    "prompt engineering", "rag", "retrieval augmented generation",
    "vector database", "embeddings", "fine-tuning", "lora", "rlhf",
    "chatgpt", "gpt", "claude", "llm", "generative ai",
]

SOFT_SKILLS = [
    "communication", "teamwork", "collaboration", "leadership",
    "problem solving", "critical thinking", "adaptability", "creativity",
    "time management", "project management", "presentation",
    "negotiation", "conflict resolution", "emotional intelligence",
    "decision making", "analytical thinking", "attention to detail",
    "self-motivated", "proactive", "fast learner", "multitasking",
    "mentoring", "coaching", "stakeholder management", "agile",
    "scrum", "kanban", "cross-functional", "strategic planning",
    "product thinking", "customer focus", "user empathy",
]

# ---------------------------------------------------------------------------
# Composite dictionary (category → list) and flat set for fast lookups
# ---------------------------------------------------------------------------

SKILLS_BY_CATEGORY = {
    "Programming Languages": PROGRAMMING_LANGUAGES,
    "Frameworks & Tools":    FRAMEWORKS_AND_TOOLS,
    "Data & ML":             DATA_AND_ML,
    "Soft Skills":           SOFT_SKILLS,
}

# Flat lowercase set for O(1) membership checks
ALL_SKILLS: set = {
    skill
    for skills in SKILLS_BY_CATEGORY.values()
    for skill in skills
}

# Sorted list for display purposes
ALL_SKILLS_SORTED: list = sorted(ALL_SKILLS)


def get_skills_by_category(category: str) -> list:
    """
    Return the list of skills for a given category name.

    Args:
        category: One of 'Programming Languages', 'Frameworks & Tools',
                  'Data & ML', 'Soft Skills'

    Returns:
        List of skill strings, or an empty list if category not found.
    """
    return SKILLS_BY_CATEGORY.get(category, [])


def get_all_skills() -> set:
    """Return the complete flat set of all skills (lowercase)."""
    return ALL_SKILLS


def skill_exists(skill: str) -> bool:
    """Case-insensitive check for whether a skill is in the database."""
    return skill.lower().strip() in ALL_SKILLS
