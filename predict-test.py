
import requests

host = 'churn-serving-env.eba-siqdeq9s.us-east-1.elasticbeanstalk.com.'
url = f'http://{host}/predict'

customer_id = 'xyz-1234'
customer = customer = {
    "lead_source": "organic_search",
    "industry": "retail",
    "employment_status": "self_employed",
    "location": "africa",
    "number_of_courses_viewed": 1,
    "annual_income": 83115.0,
    "interaction_count": 1,
    "lead_score": 0.15,
}

response = requests.post(url, json=customer).json()
print(response)

if response['churn'] == True:
    print(f'Sending a promotional email to {customer_id } customer!')
else: print(f'Not sending a promotional email to {customer_id } customer.')



