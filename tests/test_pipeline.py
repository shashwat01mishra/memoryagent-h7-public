import sys
sys.path.append('.')

from h7.pipeline import run_h7_experiment, print_experiment_results

with open('tests/sample.txt', 'r') as f:
    text = f.read()

query = "What is the iterative procedure for finding final temperature given enthalpy change?"

response = """To find the final temperature given enthalpy change, an iterative 
procedure is used. First, make an initial guess for the final temperature. 
Second, substitute that guess into the mean heat capacity relation. 
Third, use the computed mean heat capacity to calculate an updated temperature. 
Repeat until the value converges within acceptable tolerance."""

results = run_h7_experiment(text, query, response)
print_experiment_results(results)