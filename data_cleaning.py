import pandas as pd
import re

def clean_text(text):
    if text is None:
        return ""
    
    # convert numbers to string
    text = str(text)

    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = text.strip()

    return text


def load_and_clean_data(path):
    df = pd.read_csv(path)

    text_columns = [
        'name_a', 'name_b',
        'email_a', 'email_b',
        'phone_a', 'phone_b',
        'city_a', 'city_b'
    ]

    for col in text_columns:
        df[col] = df[col].apply(clean_text)

    return df
