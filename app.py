import re
from flask import Flask, render_template, request
from skill import recommend_skills, df, cluster_results

app = Flask(__name__)


# --------------------------------
# HOMEPAGE
# --------------------------------
@app.route("/")
def home():
    return render_template("index.html", result={})
# STUDENT ASSESSMENT PAGE
@app.route("/assessment")
def assessment():
    return render_template("assessment.html")
# CAREERS PAGE
@app.route("/careers")
def careers():
    return render_template("careers.html")
# COURSES AND PROJECTS PAGE
@app.route("/resources")
def resources():
    return render_template("resources.html")
# ABOUT PAGE
@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/job-analyzer")
def job_analyzer():
    return render_template("job_analyzer.html")


@app.route("/analyze-job", methods=["POST"])
def analyze_job():

    student_name = request.form.get("student_name", "")
    student_skills = request.form.get("student_skills", "").lower()
    job_description = request.form.get("job_description", "").lower()

    skill_keywords = [
        "python", "java", "sql", "machine learning",
        "deep learning", "statistics", "excel",
        "power bi", "tableau", "html", "css",
        "javascript", "react", "flask", "django",
        "data analysis", "communication",
        "problem solving", "cloud computing",
        "aws", "azure", "tensorflow"
    ]

    required_skills = []

    for skill in skill_keywords:
        pattern = r'\b' + re.escape(skill) + r'\b'

        if re.search(pattern, job_description):
            required_skills.append(skill)

    matched_skills = [
        skill for skill in required_skills
        if skill in student_skills
    ]

    missing_skills = [
        skill for skill in required_skills
        if skill not in student_skills
    ]

    course_map = {
        "python": "Python Programming for Beginners",
        "sql": "SQL and Database Management",
        "machine learning": "Machine Learning Fundamentals",
        "deep learning": "Deep Learning with Python",
        "statistics": "Statistics for Data Science",
        "excel": "Excel for Data Analysis",
        "data analysis": "Data Analysis with Python",
        "communication": "Professional Communication Skills"
    }

    project_map = {
        "python": "Build a Python Calculator",
        "sql": "Create a Student Database System",
        "machine learning": "Build a Student Prediction Model",
        "deep learning": "Create an Image Classification Project",
        "statistics": "Perform Statistical Analysis",
        "excel": "Create an Excel Sales Dashboard",
        "data analysis": "Analyze a Student Performance Dataset",
        "communication": "Prepare and Present a Technical Project"
    }

    recommended_courses = [
        course_map[skill]
        for skill in missing_skills
        if skill in course_map
    ]

    recommended_projects = [
        project_map[skill]
        for skill in missing_skills
        if skill in project_map
    ]

    if required_skills:
        match_percentage = round(
            len(matched_skills) / len(required_skills) * 100, 2
        )
    else:
        match_percentage = 0

    return render_template(
        "job_results.html",
        student_name=student_name,
        required_skills=required_skills,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        match_percentage=match_percentage,
        recommended_courses=recommended_courses,
        recommended_projects=recommended_projects
    )


# --------------------------------
# CAREER AND SKILL GAP ANALYSIS
# --------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    # Student information
    name = request.form.get("name", "")
    career = request.form.get("career", "")
    year = request.form.get("year", "")
    skills = request.form.getlist("skills")

    # Academic information
    cgpa = request.form.get("cgpa", "")

    # Project experience
    project_experience = request.form.get(
        "project_experience", ""
    )
    project_name = request.form.get("project_name", "")
    project_description = request.form.get(
        "project_description", ""
    )

    # Validate CGPA
    try:
        cgpa = float(cgpa)

        if not 0 <= cgpa <= 10:
            raise ValueError

    except (ValueError, TypeError):
        return render_template(
            "index.html",
            name=name,
            error="Please enter a valid CGPA between 0 and 10."
        )

    # Run existing skill recommendation
    result = recommend_skills(career, skills)

    # Handle recommendation errors
    if "error" in result:
        return render_template(
            "index.html",
            name=name,
            error=result["error"]
        )

    # Add submitted student information to results
    result["student_cgpa"] = cgpa
    result["academic_year"] = year
    result["project_experience"] = project_experience
    result["project_name"] = project_name
    result["project_description"] = project_description

    return render_template(
    "results.html",
    name=name,
    result=result,
    year=year,
    cgpa=cgpa,
    project_experience=project_experience,
    project_name=project_name,
    project_description=project_description
)


# --------------------------------
# ANALYTICS DASHBOARD
# --------------------------------
@app.route("/dashboard")
def dashboard():

    # Total student records
    total_students = len(df)

    # Career distribution
    career_counts = (
        df["career_interest"]
        .value_counts()
        .to_dict()
    )

    # Average CGPA by career
    average_cgpa = (
        df.groupby("career_interest")["cgpa"]
        .mean()
        .round(2)
        .to_dict()
    )

    # K-Means clustering results
    cluster_data = cluster_results.to_dict(
        orient="records"
    )

    return render_template(
        "dashboard.html",
        total_students=total_students,
        career_counts=career_counts,
        average_cgpa=average_cgpa,
        cluster_data=cluster_data
    )


# --------------------------------
# RUN FLASK APPLICATION
# --------------------------------
if __name__ == "__main__":
    app.run(debug=True)
