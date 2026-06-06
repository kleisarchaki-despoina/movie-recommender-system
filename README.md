# Movie Recommendation Systems & Data Analysis

This repository features a production-grade personalization pipeline designed to build, optimize, and evaluate a comprehensive **Movie Recommendation System** using the MovieLens dataset. 

The core of the project involves implementing a low-rank **Matrix Factorization model trained from scratch via Stochastic Gradient Descent (SGD)** to predict user preferences and mitigate cold-start limitations.

## Advanced Technical Implementations

- **Exploratory Data Analysis & Trend Mapping:** Analyzed multi-genre tags, evaluated target feature distributions, and tracked structural shifts in user rating preferences across different cinematic eras.
- **Statistical Regularization (Shrinkage):** Implemented weighted statistical averages to address sample size volatility, preventing low-sample or obscure movie categories from skewing top recommendations.
- **Matrix Factorization via SGD from Scratch:** Engineered a low-rank latent factor decomposition framework entirely from scratch. Formulated latent vectors for users and items, optimizing parameters via explicit **Stochastic Gradient Descent (SGD)** loops.
- **Predictive Validation:** Performance-tested the latent factorization loops using Root Mean Squared Error (**RMSE**) to track loss convergence across epochs.
- **Cold-Start Fallback Frameworks:** Developed robust demographic and content-based recommendation heuristics to handle completely new users without existing historical profiles.
- **Advanced Strategy Filtering:** Designed domain-specific constraints (e.g., *Strict Modern Action Strategy*) utilizing year benchmarks, rating frequency thresholds (popularity filtering), and strict genre alignment to isolate high-energy blockbusters.

## Strategic Personalization Insights

- **Convergence Stability:** The custom-built SGD optimization loops demonstrated clear mathematical learning patterns, systematically minimizing global RMSE across iterative latent space vector mappings.
- **Heuristic Strategy Evolution:** Moving from a loose broad-genre query to a popularity-bounded filter (minimum 5,000 ratings, post-1998 releases) successfully eliminated contextual noise. It bypassed slow psychological titles and correctly delivered high-pacing sci-fi and blockbuster action franchises, closely matching target implicit user profiles.

## Repository Structure

- `movie_recommendation_systems.ipynb` - The primary production Jupyter Notebook containing the full data analytics, custom SGD Matrix Factorization loops, and product heuristic implementations.

## Tech Stack & Libraries
- **Language:** Python
- **Algorithms Built-from-Scratch:** Low-Rank Matrix Factorization via Stochastic Gradient Descent (SGD)
- **Data Engineering & Analytics:** Pandas, NumPy
- **Data Visualization Frameworks:** Seaborn, Matplotlib

## License
This project is licensed under the MIT License - see the LICENSE file for details.