# -----------------------spam detection

import pandas as pd
import zipfile
import requests
import os
from io import BytesIO

# دانلود و پردازش در یک مرحله
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"

print("در حال دانلود و پردازش دیتاست...")
response = requests.get(url)
with zipfile.ZipFile(BytesIO(response.content)) as z:
    # پیدا کردن فایل اصلی
    for file_name in z.namelist():
        if 'SMSSpamCollection' in file_name:
            print(f"پیدا کردن فایل: {file_name}")
            with z.open(file_name) as f:
                # خواندن دیتاست - این دیتاست با tab جدا شده
                df = pd.read_csv(f, sep='\t', names=['label', 'message'], encoding='utf-8')
            break


print(df.sample(10))

# --------> imports

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB, GaussianNB

# ----------

label = df['label'].map({'ham' : 0, 'spam' : 1})
data = df['message']

X_train, X_test, y_train, y_test = train_test_split(data, label, test_size=0.3, random_state=42)

cvec = CountVectorizer()

X_train_count = cvec.fit_transform(X_train.values)
X_train_count = X_train_count.toarray()

mnb = MultinomialNB()
mnb.fit(X_train_count, y_train)

X_test_count = cvec.transform(X_test)

mnb.score(X_test_count, y_test)

emails = ['Hey parsa, can you join me to watch the new series of the starwars to night?',
          'Upto 20% discount to have the final product just for 20$']

emails_count = cvec.transform(emails)
mnb.predict(emails_count)

emails2 = [
    # SPAM emails
    'Get $50,000 Loan Approved in 24 Hours! Need urgent cash? We offer instant loans up to $50,000 with no credit check! Approval guaranteed for all applicants. Click here: http://bit.ly/quickloan-2024 This is a limited time offer. Act now!',
    
    'INVOICE #INV-7842-OVERDUE Your Amazon Prime payment of $199.99 failed. Please update your payment method immediately to avoid service interruption. View invoice: http://amzn-payment.secure-login.biz',
    
    'CONGRATULATIONS! You have WON $1,000,000! You have been selected as the winner of World Lottery 2024! Claim your prize by paying a small processing fee of $49.99. Reply with your bank details. This offer expires in 24 hours.',
    
    'Cheap Meds - 80% Discount Looking for affordable medications? We sell Viagra, Cialis, Xanax without prescription. Worldwide discreet shipping. Visit: http://cheap-meds-online.top All major credit cards accepted.',
    
    'Security Alert: Unusual Login Attempt We detected a suspicious login attempt from Nigeria. Verify your account immediately: http://paypal-verify-account.security-login.com Failure to verify within 12 hours will result in account suspension.',
    
    # HAM emails
    'Meeting Reminder: Q3 Planning Hi Team, Just a reminder about our Q3 planning meeting tomorrow at 2 PM in Conference Room B. Please bring your department reports. Best, Sarah Johnson',
    
    'Hey Alex, Are you free for dinner this Friday? Jen suggested trying that new Italian place downtown. Let me know what time works for you. Cheers, Mike',
    
    'Your Amazon Order Confirmation Hello John, Thank you for your order. We will send a confirmation when your item ships. Order details: Wireless Headphones: $89.99 Estimated delivery: March 15-18',
    
    'This Week Tech News Digest Welcome to your weekly Tech Digest! Top stories: New smartphone features announced, AI advancements in healthcare, Cybersecurity trends to watch. Read more at our website.',
    
    'Appointment Reminder: Dr. Smith on March 12 Dear Patient, This is a reminder for your appointment with Dr. Smith on March 12 at 10:30 AM. Please arrive 15 minutes early. Call 555-123-4567 to reschedule.'
]

emails2_count = cvec.transform(emails2)
mnb.predict(emails2_count)