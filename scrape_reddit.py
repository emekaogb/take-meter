import requests
import json
import csv
from datetime import datetime
from typing import List, Dict
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LABELS = ["Contestants", "Couples", "Drama", "Fan Reactions"]
SUBREDDIT = "LoveIslandUSA"

# Headers to mimic a real browser request
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.9',
    'Accept-Encoding': 'gzip, deflate',
    'DNT': '1',
    'Connection': 'keep-alive',
    'Upgrade-Insecure-Requests': '1'
}


def create_session() -> requests.Session:
    """Create a requests session with retry logic"""
    session = requests.Session()

    retry_strategy = Retry(
        total=3,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "OPTIONS"],
        backoff_factor=1
    )

    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(HEADERS)

    return session


def fetch_recent_posts(limit: int = 100, sort: str = "new") -> List[Dict]:
    """
    Fetch recent posts from r/LoveIslandUSA using JSON endpoint

    Args:
        limit: Number of posts to fetch
        sort: Sort order - 'new', 'hot', 'top'

    Returns:
        List of post dictionaries with metadata
    """
    posts = []
    after = None
    session = create_session()

    # Fetch in batches of 100 (Reddit's limit per request)
    # Note: old.reddit.com sometimes works better than reddit.com
    while len(posts) < limit:
        url = f"https://old.reddit.com/r/{SUBREDDIT}/{sort}.json"
        params = {
            'limit': min(100, limit - len(posts)),
            'after': after
        }

        try:
            response = session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            if 'data' not in data or 'children' not in data['data']:
                print("Error: Unexpected response structure")
                break

            children = data['data']['children']
            if not children:
                break

            for child in children:
                if len(posts) >= limit:
                    break

                post_info = child['data']
                posts.append({
                    "post_id": post_info['id'],
                    "title": post_info['title'],
                    "text": post_info['selftext'],
                    "author": post_info['author'],
                    "score": post_info['score'],
                    "num_comments": post_info['num_comments'],
                    "created_utc": datetime.fromtimestamp(post_info['created_utc']).isoformat(),
                    "url": post_info['url'],
                    "label": None,
                    "confidence": None
                })

            # Get the 'after' token for pagination
            after = data['data']['after']

            # Be respectful with rate limiting
            time.sleep(1)

        except requests.RequestException as e:
            print(f"Error fetching posts: {e}")
            if "403" in str(e):
                print("\n⚠️  Reddit is blocking this request (403 Forbidden)")
                print("Try one of these:")
                print("  1. Wait a few minutes and try again")
                print("  2. Use a different sort filter (e.g., 'hot' or 'top')")
                print("  3. Check if you need to use old.reddit.com instead")
            break

    return posts


def fetch_top_comments(post_id: str, limit: int = 5) -> List[Dict]:
    """
    Fetch top comments from a specific post using JSON endpoint

    Args:
        post_id: Reddit post ID
        limit: Number of comments to fetch

    Returns:
        List of comment dictionaries
    """
    url = f"https://www.reddit.com/r/{SUBREDDIT}/comments/{post_id}.json"

    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()

        comments = []
        if len(data) > 1:
            comments_section = data[1]['data']['children']
            for i, comment in enumerate(comments_section[:limit]):
                if comment['kind'] != 't1':  # Skip non-comment entries
                    continue

                comment_info = comment['data']
                comments.append({
                    "comment_id": comment_info['id'],
                    "text": comment_info['body'],
                    "author": comment_info['author'],
                    "score": comment_info['score'],
                    "post_id": post_id,
                    "label": None,
                    "confidence": None
                })

        return comments

    except requests.RequestException as e:
        print(f"Error fetching comments: {e}")
        return []


def save_to_csv(data: List[Dict], filename: str = "love_island_posts.csv"):
    """Save posts to CSV for labeling"""
    if not data:
        print("No data to save")
        return

    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

    print(f"Saved {len(data)} posts to {filename}")


def save_to_json(data: List[Dict], filename: str = "love_island_posts.json"):
    """Save posts to JSON for labeling"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(data)} posts to {filename}")


def validate_label(label: str) -> bool:
    """Check if label is valid"""
    return label in LABELS or label is None


def main():
    print(f"Fetching recent posts from r/{SUBREDDIT}...")
    posts = fetch_recent_posts(limit=100, sort="new")

    print(f"\nRetrieved {len(posts)} posts")

    if posts:
        # Save in multiple formats for flexibility
        save_to_csv(posts)
        save_to_json(posts)

        print("\nSample posts:")
        for i, post in enumerate(posts[:3]):
            print(f"\n{i+1}. Title: {post['title']}")
            print(f"   Text: {post['text'][:100]}..." if post['text'] else "   Text: [selfpost]")
            print(f"   Author: {post['author']}")
            print(f"   Comments: {post['num_comments']}")
    else:
        print("No posts retrieved")


if __name__ == "__main__":
    main()
