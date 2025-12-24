def create_features(df):
    df['name_match'] = (df['name_a'] == df['name_b']).astype(int)
    df['email_match'] = (df['email_a'] == df['email_b']).astype(int)
    df['phone_match'] = (df['phone_a'] == df['phone_b']).astype(int)
    df['city_match'] = (df['city_a'] == df['city_b']).astype(int)

    features = df[
        ['name_match', 'email_match', 'phone_match', 'city_match']
    ]
    target = df['label']

    return features, target
