# Food Recommendation System

A robust, industry-grade recommendation engine built with FastAPI, utilizing a multi-database architecture and hybrid recommendation strategies (Collaborative Filtering + Content-Based Filtering).

## 🚀 Overview

This system provides personalized food recommendations for users across various contexts:
- **Home Feed**: Personalized suggestions based on user taste profiles and time of day (meal slots).
- **Restaurant Page**: Popular and personalized items within a specific restaurant.
- **Item Page**: "Frequently Bought Together" suggestions using Collaborative Filtering.
- **Search Re-ranking**: Real-time re-ranking of search results based on user affinity and item availability.

## 🛠️ Tech Stack

- **Backend**: FastAPI (Python 3.8+)
- **Databases**:
  - **PostgreSQL**: Relational data (Users, Restaurants, Orders, Events).
  - **MongoDB**: Unstructured data (User Taste Profiles, Menu Items).
  - **Redis**: Fast caching for generated recommendations.
  - **Apache Solr**: Full-text search and item retrieval.
- **Machine Learning**: 
  - **Implicit (BPR)**: Bayesian Personalized Ranking for collaborative filtering.
  - **Scikit-learn**: TF-IDF for content-based matching.
  - **Pandas/Numpy/Scipy**: Data processing and matrix operations.

## 📁 Project Structure

```text
├── recommendation/
│   ├── ml/             # ML Models (BPR, TF-IDF) and training scripts
│   ├── services/       # Business logic (Candidate Gen, Scoring, Ranking)
│   ├── main.py         # FastAPI application & endpoints
│   ├── config.py       # Database & service configurations
│   └── schemas.py      # Pydantic models for API
├── scripts/
│   ├── init_db.py      # Database schema initialization and seeding
│   └── train_models.py # (Optional) model training orchestration
├── data/               # Local database volumes (Git ignored)
├── docker-compose.yml  # Infrastructure setup (Postgres, Mongo, Redis, Solr)
└── requirements.txt    # Python dependencies
```

## ⚙️ Setup & Installation

### 1. Prerequisites
- Python 3.8 or higher
- Docker and Docker Compose

### 2. Clone the Repository
```bash
git clone <repository-url>
cd "Food Recommendation system"
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Start Infrastructure
Start the required databases using Docker Compose:
```bash
docker-compose up -d
```
This will spin up PostgreSQL, MongoDB, Redis, and Solr containers.

### 5. Initialize Databases
Seed the system with initial schema and test data:
```bash
python scripts/init_db.py
```

### 6. Train Recommendation Models
Train the BPR and TF-IDF models using the interaction data:
```bash
python recommendation/ml/train_bpr.py
```

## 🏃 Running the Application

Start the FastAPI server:
```bash
uvicorn recommendation.main:app --host 0.0.0.0 --port 8000 --reload
```
The API will be available at `http://localhost:8000`.

### 📚 API Documentation
- **Interactive Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

## 📡 Key API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/v1/recommendations/home` | `GET` | Get personalized home feed for a user. |
| `/api/v1/recommendations/restaurant/{id}` | `GET` | Get recommendations for a specific restaurant. |
| `/api/v1/recommendations/item/{id}` | `GET` | Get similar items (Bought Together). |
| `/api/v1/recommendations/popular` | `GET` | Fallback popular items for cold start. |
| `/internal/recommendations/rerank` | `POST` | Internal endpoint to re-rank search results. |

