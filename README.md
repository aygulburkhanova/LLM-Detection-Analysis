AI vs. Human Text Detector
Project Overview
This repository contains a comprehensive system for distinguishing between human-written and AI-generated text. Leveraging a dataset of nearly 487,000 records, the project focuses on identifying "digital fingerprints" left by Large Language Models (LLMs) compared to natural human writing.

The system includes:

Exploratory Data Analysis (EDA): Visualizing class distributions and linguistic patterns.

Model Training: A balanced pipeline using TF-IDF vectorization and Logistic Regression.

Detection Interface: Both Command-Line (CLI) and Graphical User Interfaces (GUI) for real-time text analysis.

Dataset Summary
The project utilizes the AI vs. Human Text Dataset, which provides a massive scale for robust model training.

Total Records: 487,235

Human-written (Label 0): 305,797 samples

AI-generated (Label 1): 181,438 samples

Data Integrity: 0 null values, ensuring high-quality training input.

Features
Scalable Preprocessing: Optimized to handle large-scale text data efficiently using pandas and scikit-learn.

Feature Extraction: Utilizes N-grams (unigrams to trigrams) to capture complex stylistic patterns.

Hybrid Interface: A user-friendly Tkinter GUI for interactive testing and a robust CLI for batch processing.

Research-Ready: Includes a Jupyter Notebook (graph.ipynb) with detailed visualizations for academic reporting.

Getting Started
1. Prerequisites
Ensure you have Python 3.8+ installed. Install the required dependencies:

Bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib kagglehub
2. Dataset Setup
The data is handled automatically via kagglehub.

The script points to: .\kagglehub\datasets\shanegerami\ai-vs-human-text\versions\1\AI_Human.csv.

On the first run of the training script, the dataset will be verified or downloaded locally.

3. Usage
Exploratory Analysis: Open graph.ipynb to view dataset visualizations and statistical insights.

Training: Run the training script to generate the models:

Bash
python train.py
Detection: Launch the main application (defaults to GUI):

Bash
python main.py --mode gui
Technical Limitations
Language: Optimized primarily for English text due to TF-IDF stop-word filtering.

Input Length: For reliable results, a minimum of 20-30 words is recommended, though the system accepts shorter inputs.

Detection Method: Uses statistical analysis; performance may vary against highly creative or human-tuned AI outputs.

Research & Academic Context
This project is developed as part of ongoing research into Machine Learning and Computer Vision applications at the Tashkent University of Information Technologies (TUIT). It serves as a foundation for understanding automated content moderation and the evolution of LLM-generated media.