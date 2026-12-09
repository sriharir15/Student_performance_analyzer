"""AI Student Performance Analyzer (Task AI-SS-010). Run: python analyzer.py"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = "outputs"
LABELS = ["Low", "Average", "Good", "Excellent"]
FEATURES = ["age", "year_of_study", "cgpa", "attendance", "hours_studied", "previous_gpa",
            "study_hours_per_week", "projects_completed", "certifications", "internship"]
CLUSTER_FEATURES = ["cgpa", "attendance", "hours_studied", "study_hours_per_week",
                    "projects_completed"]


def create_data(n=500, seed=42):
    """Generate synthetic student records."""
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "student_id": [f"S{i:03d}" for i in range(1, n + 1)],
        "age": r.integers(18, 26, n),
        "year_of_study": r.integers(1, 5, n),
        "cgpa": r.uniform(5, 9.5, n).round(2),
        "attendance": r.uniform(60, 100, n).round(1),
        "hours_studied": r.uniform(1, 10, n).round(1),
        "previous_gpa": r.uniform(5, 9, n).round(2),
        "study_hours_per_week": r.integers(5, 40, n),
        "projects_completed": r.integers(0, 10, n),
        "certifications": r.integers(0, 5, n),
        "internship": r.choice([0, 1], n, p=[0.6, 0.4]),  # 1 = has experience
    })
    score = (df.cgpa / 10 * 0.3 + df.attendance / 100 * 0.2 + df.hours_studied / 10 * 0.2
             + df.projects_completed / 10 * 0.15 + df.study_hours_per_week / 40 * 0.15) * 10
    df["score"] = (score + r.normal(0, 0.3, n)).clip(0, 10).round(2)
    df["category"] = pd.cut(df.score, [0, 5, 6.5, 7.5, 10], labels=LABELS,
                            include_lowest=True).astype(str)
    return df


def save(name):
    plt.tight_layout()
    plt.savefig(f"{OUT}/{name}.png", dpi=120)
    plt.close()


def explore(df):
    """Charts for exploratory analysis."""
    df.category.value_counts().reindex(LABELS).plot.bar(title="Students per category", rot=0)
    save("distribution")
    corr = df[FEATURES + ["score"]].corr()
    plt.figure(figsize=(9, 7))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(corr)), corr.columns, rotation=90)
    plt.yticks(range(len(corr)), corr.columns)
    plt.colorbar()
    plt.title("Feature correlation")
    save("correlation")


def train(df):
    """Tune a Random Forest and compare it with Logistic Regression."""
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df.category, test_size=0.2, random_state=42, stratify=df.category)
    search = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        {"n_estimators": [100, 200], "max_depth": [5, 10, None]}, cv=5, scoring="f1_macro")
    search.fit(X_train, y_train)
    model = search.best_estimator_
    pred = model.predict(X_test)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logistic.fit(X_train, y_train)

    result = (
        f"Best settings: {search.best_params_}\n"
        f"Random Forest accuracy: {accuracy_score(y_test, pred):.2%}\n"
        f"Logistic Regression accuracy: {accuracy_score(y_test, logistic.predict(X_test)):.2%}\n"
        f"Baseline (always the commonest class): {(y_test == y_train.mode()[0]).mean():.2%}\n\n"
        + classification_report(y_test, pred, labels=LABELS, zero_division=0))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=LABELS)
    save("confusion_matrix")
    pd.Series(model.feature_importances_, FEATURES).sort_values().plot.barh(
        title="Feature importance")
    save("feature_importance")
    return model, result


def cluster(df, k=3):
    """Group similar students with K-means."""
    scaled = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    df["cluster"] = KMeans(k, n_init=10, random_state=42).fit_predict(scaled) + 1
    for c, group in df.groupby("cluster"):
        plt.scatter(group.attendance, group.cgpa, s=12, label=f"Cluster {c}")
    plt.xlabel("Attendance (%)")
    plt.ylabel("CGPA")
    plt.legend()
    save("clusters")
    summary = df.groupby("cluster")[CLUSTER_FEATURES + ["score"]].mean().round(2)
    summary["size"] = df.cluster.value_counts()
    return summary


def recommend(s):
    rules = [
        (s["cgpa"] < 7, "Improve CGPA: get tutoring or extra study material."),
        (s["attendance"] < 75, "Raise attendance to at least 75%."),
        (s["hours_studied"] < 3, "Study at least 3 hours a day."),
        (s["projects_completed"] < 3, "Complete more practical projects."),
    ]
    tips = [text for applies, text in rules if applies]
    return tips or ["Keep up your current study habits."]


def student_report(df, model, student_id):
    match = df[df.student_id == student_id.strip().upper()]
    if match.empty:
        return "Student not found"
    s = match.iloc[0]
    predicted = model.predict(match[FEATURES])[0]
    confidence = model.predict_proba(match[FEATURES]).max()
    lines = [f"Report for {s.student_id}", f"CGPA: {s.cgpa}", f"Attendance: {s.attendance}%",
             f"Score: {s.score}/10 ({s.category})",
             f"Model prediction: {predicted} ({confidence:.0%} confidence)", "Recommendations:"]
    return "\n".join(lines + [f"- {t}" for t in recommend(s)])


def main():
    os.makedirs(OUT, exist_ok=True)
    df = create_data()
    explore(df)
    model, result = train(df)
    summary = cluster(df)
    at_risk = df[(df.category == "Low") | (df.attendance < 65)]
    report = (f"STUDENT PERFORMANCE REPORT\n\nStudents: {len(df)}\n"
              f"Average score: {df.score.mean():.2f}\n"
              f"{df.category.value_counts().reindex(LABELS).to_string()}\n\n"
              f"MODEL\n{result}\nCLUSTERS\n{summary.T.to_string()}\n\n"
              f"At-risk students: {len(at_risk)}\n")
    df.to_csv(f"{OUT}/students.csv", index=False)
    at_risk.to_csv(f"{OUT}/at_risk.csv", index=False)
    with open(f"{OUT}/report.txt", "w") as f:
        f.write(report)
    print(report)
    print(student_report(df, model, "S001"))
    while True:
        try:
            sid = input("\nEnter a student ID (or press Enter to quit): ")
        except EOFError:
            break
        if not sid.strip():
            break
        print(student_report(df, model, sid))


if __name__ == "__main__":
    main()
