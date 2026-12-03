
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# --------------------------------
# LOAD STUDENT DATASET
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "skill_gap_career_path_dataset.csv"

df = pd.read_csv(DATASET_PATH)
df = df.drop_duplicates()

# Fill missing numerical values
for col in df.select_dtypes(include="number").columns:
    df[col] = df[col].fillna(df[col].median())

# Fill missing text values
for col in df.select_dtypes(include="object").columns:
    if df[col].isnull().any():
        mode = df[col].mode()
        df[col] = df[col].fillna(
            mode.iloc[0] if not mode.empty else "Unknown"
        )

print("Dataset loaded successfully!")
print("Total student records:", len(df))


# --------------------------------
# JOB ROLE SKILL REQUIREMENTS
# --------------------------------

JOB_REQUIREMENTS = {

    "Data Scientist": {
        "description": "Analyze data, build predictive models and extract useful insights.",
        "skills": [
            "python", "sql", "statistics", "machine_learning"
        ]
    },

    "Data Analyst": {
        "description": "Analyze business data and prepare reports and visualizations.",
        "skills": [
            "python", "sql", "statistics", "excel"
        ]
    },

    "Python Developer": {
        "description": "Develop applications and software using Python.",
        "skills": [
            "python", "sql", "problem_solving"
        ]
    },

    "Java Developer": {
        "description": "Develop software applications using Java.",
        "skills": [
            "java", "sql", "problem_solving"
        ]
    },

    "Web Developer": {
        "description": "Build and maintain interactive websites and web applications.",
        "skills": [
            "html_css", "javascript", "python"
        ]
    },

    "ML Engineer": {
        "description": "Develop and implement machine learning models and systems.",
        "skills": [
            "python", "machine_learning", "statistics", "sql"
        ]
    }
}


# --------------------------------
# NORMALIZE SKILL NAMES
# --------------------------------

aliases = {
    "html": "html_css",
    "css": "html_css",
    "html css": "html_css",
    "machine learning": "machine_learning",
    "machine_learning": "machine_learning",
    "problem solving": "problem_solving",
    "data analysis": "data_analysis",
    "javascript": "javascript",
    "python": "python",
    "sql": "sql",
    "java": "java",
    "excel": "excel",
    "statistics": "statistics",
    "communication": "communication"
}


def normalize_skill(skill):

    skill = str(skill).lower().strip()
    skill = skill.replace("_", " ")

    return aliases.get(skill, skill.replace(" ", "_"))


# --------------------------------
# SKILL GAP AND JOB REQUIREMENT ANALYSIS
# --------------------------------

def recommend_skills(career, current_skills):

    # Check selected career
    if career not in JOB_REQUIREMENTS:
        return {
            "error": "Career not found. Please select a valid career."
        }

    # Get job role information
    job_info = JOB_REQUIREMENTS[career]

    required_skills = [
        normalize_skill(skill)
        for skill in job_info["skills"]
    ]

    # Normalize student's skills
    if isinstance(current_skills, str):
        current_skills = current_skills.split(",")

    current = {
        normalize_skill(skill)
        for skill in current_skills
        if str(skill).strip()
    }

    # Compare student skills with job requirements
    matched_skills = [
        skill for skill in required_skills
        if skill in current
    ]

    missing_skills = [
        skill for skill in required_skills
        if skill not in current
    ]

    # Calculate match percentage
    match_percentage = round(
        (len(matched_skills) / len(required_skills)) * 100,
        2
    )

    # Find students in the selected career group
    career_data = df[
        df["career_interest"].astype(str).str.lower()
        == career.lower()
    ]

    # Dataset statistics
    if not career_data.empty:
        total_students = len(career_data)
        average_cgpa = round(career_data["cgpa"].mean(), 2)
        average_skill_gap = round(
            career_data["total_skill_gap"].mean(), 2
        )
    else:
        total_students = 0
        average_cgpa = 0
        average_skill_gap = 0

   # Course recommendations based on missing skills

    # Course recommendations
    course_recommendations = {
        "python": "Python Programming Course",
        "sql": "SQL for Beginners",
        "statistics": "Statistics for Data Science",
        "machine_learning": "Machine Learning Fundamentals",
        "java": "Java Programming",
        "problem_solving": "Data Structures and Problem Solving",
        "excel": "Microsoft Excel for Data Analysis",
        "html_css": "HTML and CSS Web Development",
        "javascript": "JavaScript Fundamentals"
    }

    # Project recommendations
    project_recommendations = {
        "python": "Build a Python Calculator",
        "sql": "Create a Student Database Management System",
        "statistics": "Perform Statistical Analysis on Student Data",
        "machine_learning": "Build a Machine Learning Prediction Model",
        "java": "Develop a Library Management System",
        "problem_solving": "Solve Data Structures and Algorithms Problems",
        "excel": "Create an Excel Sales Analysis Dashboard",
        "html_css": "Build a Personal Portfolio Website",
        "javascript": "Create an Interactive To-Do List"
    }

    # Learning roadmap
    learning_roadmap = [
        f"Learn {skill.replace('_', ' ').title()}"
        for skill in missing_skills
    ]

    # Generate course recommendations
    recommended_courses = [
        course_recommendations[skill]
        for skill in missing_skills
        if skill in course_recommendations
    ]

    # Generate project recommendations
   
    recommended_projects = [
        project_recommendations[skill]
        for skill in missing_skills
        if skill in project_recommendations
    ]

    print("Missing skills:", missing_skills)
    print("Recommended projects:", recommended_projects)

    return {
        "career": career,
        "job_description": job_info["description"],
        "required_skills": required_skills,
        "total_students": total_students,
        "average_cgpa": average_cgpa,
        "average_skill_gap": average_skill_gap,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "match_percentage": match_percentage,
        "learning_roadmap": learning_roadmap,
        "recommended_courses": recommended_courses,
        "recommended_projects": recommended_projects
    }




# --------------------------------
# K-MEANS STUDENT CLUSTERING
# --------------------------------

def perform_clustering():

    cluster_data = df[
        ["cgpa", "total_skill_gap"]
    ].copy()

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(cluster_data)

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    df["cluster"] = kmeans.fit_predict(scaled_data)

    cluster_summary = (
        df.groupby("cluster")
        .agg(
            total_students=("cluster", "count"),
            average_cgpa=("cgpa", "mean"),
            average_skill_gap=("total_skill_gap", "mean")
        )
        .round(2)
        .reset_index()
    )

    return cluster_summary


# Run clustering
cluster_results = perform_clustering()

print("\nK-Means Clustering Results:")
print(cluster_results)
