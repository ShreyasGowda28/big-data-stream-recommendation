import requests
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# 🔐 Twitch API Credentials
# -----------------------------
CLIENT_ID = "TWITCH_CLIENT_ID"
ACCESS_TOKEN = "TWITCH_CLIENT_ID"

headers = {
    "Client-ID": CLIENT_ID,
    "Authorization": f"Bearer {ACCESS_TOKEN}"
}

# -----------------------------
# 📡 Fetch Top 40 Live Streams
# -----------------------------
url = "https://api.twitch.tv/helix/streams?first=40"
response = requests.get(url, headers=headers)

if response.status_code == 200:

    data = response.json()["data"]

    stream_list = []

    for stream in data:
        stream_info = {
            "streamer": stream["user_name"],
            "game": stream["game_name"],
            "viewers": stream["viewer_count"]
        }
        stream_list.append(stream_info)

    df = pd.DataFrame(stream_list)

    # -----------------------------
    # 🎮 Show Top 15 Games
    # -----------------------------
    print("\n🎮 Top Available Games:\n")

    top_games = df["game"].value_counts().head(15)

    for i, game in enumerate(top_games.index, start=1):
        print(f"{i}. {game}")

    # -----------------------------
    # 🎯 Ask User Interest
    # -----------------------------
    user_input = input("\n🎯 Enter your interested game/category exactly as shown above: ")

    if user_input.lower() not in df["game"].str.lower().values:
        print("\n❌ No live streams found for that game.")
    else:

        # -----------------------------
        # 🧠 Vectorization
        # -----------------------------
        vectorizer = TfidfVectorizer()
        stream_vectors = vectorizer.fit_transform(df["game"])
        user_vector = vectorizer.transform([user_input])

        similarity_scores = cosine_similarity(user_vector, stream_vectors)
        df["similarity_score"] = similarity_scores[0]

        df["viewer_score"] = df["viewers"] / df["viewers"].max()
        df["final_score"] = 0.7 * df["similarity_score"] + 0.3 * df["viewer_score"]

        # -----------------------------
        # 🔥 1️⃣ Exact Game Recommendations
        # -----------------------------
        exact_matches = df[df["game"].str.lower() == user_input.lower()]
        exact_matches = exact_matches.sort_values(by="final_score", ascending=False)

        print("\n🚀 Top 10 Streams For Selected Game:\n")

        top_streams = exact_matches.head(10)

        for idx, row in enumerate(top_streams.iterrows(), start=1):
            row = row[1]
            stream_link = f"https://www.twitch.tv/{row['streamer']}"

            print(f"{idx}. Streamer : {row['streamer']}")
            print(f"   Game     : {row['game']}")
            print(f"   Viewers  : {row['viewers']}")
            print(f"   Score    : {round(row['final_score'], 3)}")
            print(f"   Watch    : {stream_link}")
            print("-" * 60)

        # -----------------------------
        # 🔥 2️⃣ Similar Game Recommendations
        # -----------------------------
        print("\n🎯 Similar Game Recommendations:\n")

        similar_games = df[df["game"].str.lower() != user_input.lower()]
        similar_games = similar_games.sort_values(by="similarity_score", ascending=False)

        similar_top = similar_games.head(5)

        for idx, row in enumerate(similar_top.iterrows(), start=1):
            row = row[1]
            stream_link = f"https://www.twitch.tv/{row['streamer']}"

            print(f"{idx}. Streamer : {row['streamer']}")
            print(f"   Similar Game : {row['game']}")
            print(f"   Viewers      : {row['viewers']}")
            print(f"   Similarity   : {round(row['similarity_score'], 3)}")
            print(f"   Watch        : {stream_link}")
            print("-" * 60)

else:
    print("❌ Error:", response.status_code)
