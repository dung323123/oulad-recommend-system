# 📚 Learning Activity Recommendation System (OULAD)

A learning activity recommender system built on **real student interaction data** from the **Open University Learning Analytics Dataset (OULAD)**.  
The project studies how different recommendation paradigms perform in a **curriculum-driven educational domain** and provides a lightweight web demo for interpretability.

---

## 1. Motivation

Modern Learning Management Systems (LMS) provide a large number of learning activities such as lecture materials, quizzes, discussion forums, and external resources.  
However, students often struggle to decide **what to study next**, while most LMS platforms still present content in a fixed order.

This project aims to:
- Learn from historical student interaction logs
- Recommend **the next learning activity** a student is likely to engage with
- Compare baseline, collaborative, and sequential recommendation models
- Analyze model behavior in real educational data

---

## 2. Dataset

**Open University Learning Analytics Dataset (OULAD)**  
A public academic dataset released by *The Open University (UK)*.

### Main Files Used
- `studentVle.csv`: student interaction logs (activity clicks, timestamps)
- `vle.csv`: metadata of learning activities
- `courses.csv`: course and presentation information
- `assessments.csv`, `studentAssessment.csv`: assessment metadata and scores

### Definition of an Item
In this project, an **item corresponds to a learning activity**, not a course.

Examples of activity types:
- `oucontent`: lecture materials  
- `quiz`: formative quizzes  
- `forumng`: discussion forums  
- `subpage`: supporting pages  
- `url`: external learning resources  

---

## 3. Problem Formulation

### Task
Predict the **next learning activity** a student will interact with **within a specific course session**.

### Input
- Student ID  
- Course session (module + presentation)  
- Historical interactions with learning activities  

### Output
- Top-K recommended learning activities  

---

## 4. Models Implemented

### 4.1 Popularity-based Recommendation (Baseline)

- Recommends the most frequently interacted learning activities **within each course**
- Filters out activities already seen by the student
- Non-personalized and non-sequential

Despite its simplicity, this model is a **strong baseline** due to the structured nature of educational curricula.

---

### 4.2 Collaborative Filtering (ALS)

- Uses Alternating Least Squares (ALS) matrix factorization
- Learns latent representations for students and learning activities
- Provides user-level personalization
- Does **not** explicitly model temporal order

---

### 4.3 Sequential Recommendation (GRU4Rec – Experimental)

- Models learning as a sequence of activities
- Uses GRU-based recurrent neural networks
- Predicts the next activity based on interaction history
- Included primarily for comparison and analysis

---

## 5. Evaluation

### Evaluation Strategy
- Leave-One-Out evaluation per *(student, course session)*
- The last interaction is used as ground truth
- Total evaluated cases: **28,761**

### Metrics
- **HitRate@K / Recall@K**: whether the correct item appears in top-K recommendations
- **NDCG@K**: ranking quality, giving higher weight to earlier hits

---

### Results

#### Popularity-based Recommendation

| K  | HitRate@K | NDCG@K |
|----|-----------|--------|
| 5  | 0.8272    | 0.7775 |
| 10 | 0.8711    | 0.7918 |
| 20 | 0.9124    | 0.8022 |

---

#### ALS (Collaborative Filtering)

| K  | HitRate@K | NDCG@K |
|----|-----------|--------|
| 5  | 0.7529    | 0.6795 |
| 10 | 0.8136    | 0.6991 |
| 20 | 0.8787    | 0.7156 |

---

#### GRU4Rec (Sequential Recommendation – Experimental)

- Evaluated test users: **2,877**

| K  | Recall@K | NDCG@K |
|----|----------|--------|
| 5  | 0.0459   | 0.0345 |
| 10 | 0.0587   | 0.0386 |
| 20 | 0.0706   | 0.0416 |

---

## 6. Discussion

- Popularity-based recommendation performs best due to the **curriculum-driven structure** of learning activities.
- ALS introduces personalization but does not outperform popularity, as it ignores temporal constraints inherent to learning sequences.
- GRU4Rec underperforms because interaction sequences in OULAD are typically **short, low-entropy, and strongly guided by course design**, limiting the effectiveness of purely sequential modeling.

These results reflect **true characteristics of educational data**, rather than model implementation issues.

---

## 7. Web Demo

A lightweight web application demonstrates the system by:
- Selecting a student and course session
- Choosing a recommendation model
- Displaying recommended learning activities with:
  - activity type
  - week information (if available)

The UI is intentionally minimal and focuses on **interpretability over visual complexity**.
<img width="1905" height="1022" alt="image" src="https://github.com/user-attachments/assets/51871e4a-e990-429c-b7b6-9d5c1ddea820" />



---


