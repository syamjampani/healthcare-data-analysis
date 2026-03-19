# Healthcare Data Analysis

Exploratory data analysis on a simulated healthcare claims dataset of over 2 million records.  
This project analyzes patient demographics, claim frequencies, cost distributions, and utilization trends using Python.

## Tools & Libraries
- Python 3.x
- Pandas, NumPy
- Matplotlib, Seaborn
- Jupyter Notebook

## Project Structure
```
healthcare-data-analysis/
├── data/                    # Sample data (CSV)
├── healthcare_analysis.py   # Main analysis script
├── generate_data.py         # Synthetic data generator
└── README.md
```

## Key Analysis
- Claim cost distribution by diagnosis category
- Patient age and gender demographics
- Top 10 most frequent procedures
- Monthly utilization trends
- Outlier detection on high-cost claims
- Correlation between patient age and claim cost

## How to Run
```bash
pip install pandas numpy matplotlib seaborn
python generate_data.py       # generates sample dataset
python healthcare_analysis.py # runs full analysis
```

## Sample Outputs
- Cost distribution histograms by claim type
- Heatmap of claim volume by month and region
- Bar charts for top diagnosis codes
- Scatter plots of age vs. claim amount
