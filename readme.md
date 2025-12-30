📌 Risk-Based Portfolio Optimization Using Multiple Risk Measures

 Project Overview
This project explores portfolio construction under multiple definitions of risk, going beyond traditional variance-based optimization. Using historical asset returns, the analysis compares volatility, downside risk, tail risk, and drawdown-based portfolio optimization frameworks.

The objective is to demonstrate how different risk perspectives lead to materially different portfolio allocations, an idea emphasized in the CFA Program curriculum and professional asset management.

⸻

 Key Objectives
	•	Construct portfolios using multiple risk measures
	•	Compare traditional Mean–Variance Optimization with Risk Parity
	•	Analyze robustness using tail and drawdown risk metrics
	•	Visualize covariance structure, eigenvalues, and correlations
	•	Produce interpretable, report-ready outputs

⸻

 Methodology
	•	Data: Historical daily returns of diversified assets (equities, bonds, gold)
	•	Expected Returns: Historical mean returns
	•	Covariance Estimation:
	•	Sample covariance
	•	Ledoit–Wolf shrinkage
	•	Optimization Frameworks:
	•	Minimum Variance (MV)
	•	Equal Risk Contribution (ERC / Risk Parity)
	•	Downside and tail risk optimization using Riskfolio-Lib
  
   📈 Key Visualizations
	•	Eigenvalue spectrum comparison (Sample vs Shrinkage covariance)
	•	Asset correlation heatmaps
	•	Portfolio weight allocation bar charts
	•	Risk contribution diagnostics

⸻

 Key Findings
	•	Minimum Variance portfolios concentrate heavily in low-volatility assets
	•	Risk Parity portfolios deliver more balanced risk exposure
	•	Tail-risk and drawdown-based portfolios are more conservative and robust
	•	Covariance shrinkage significantly improves optimization stability

⸻

 Tools & Libraries
	•	Python, Pandas, NumPy
	•	CVXPY
	•	Riskfolio-Lib
	•	Scikit-learn
	•	Matplotlib & Seaborn

⸻

 CFA Alignment
This project aligns with:
	•	CFA Level I & II: Quantitative Methods, Portfolio Management
	•	Risk measurement beyond variance
	•	Estimation risk and diversification

⸻

 Future Extensions
	•	CAPM / multifactor expected returns
	•	Rolling window backtesting
	•	Regime-based optimization
	•	Comparison with naïve equal-weight portfolios
