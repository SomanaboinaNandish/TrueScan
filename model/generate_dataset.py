"""
Synthetic URL dataset generator based on real-world phishing patterns
from PhiUSIIL, ISCX-URL2016, and academic literature on URL-based phishing detection.

Features mirror those used in:
- Sahingoz et al. (2019) - 17M URL features
- Mohammad et al. (2015) - PhishTank features
- Ma et al. (2009) - URL lexical features
"""

import os
import random
import string
import math
import pandas as pd
import numpy as np
from urllib.parse import urlparse

random.seed(42)
np.random.seed(42)

# ── Known domain pools ──────────────────────────────────────────────────────
LEGIT_DOMAINS = [
    "google.com","youtube.com","facebook.com","twitter.com","instagram.com",
    "linkedin.com","amazon.com","microsoft.com","apple.com","github.com",
    "wikipedia.org","reddit.com","netflix.com","spotify.com","dropbox.com",
    "stackoverflow.com","medium.com","cloudflare.com","stripe.com","paypal.com",
    "ebay.com","walmart.com","target.com","bestbuy.com","cnn.com",
    "bbc.com","nytimes.com","forbes.com","techcrunch.com","theguardian.com",
    "adobe.com","salesforce.com","oracle.com","ibm.com","cisco.com",
    "zoom.us","slack.com","notion.so","figma.com","canva.com",
]

LEGIT_PATHS = [
    "/", "/about", "/contact", "/products", "/services", "/blog",
    "/news", "/docs", "/help", "/support", "/login", "/signup",
    "/search?q=python", "/search?q=machine+learning", "/api/v1/users",
    "/en/docs/web/javascript", "/articles/2024/technology",
    "/profile/settings", "/dashboard", "/pricing",
]

SAFE_TLDS = ["com","org","net","edu","gov","io","co","uk","de","fr","jp","au"]
PHISH_TLDS = ["tk","ml","ga","cf","gq","xyz","top","club","online","site",
              "info","biz","click","link","loan","win","download","review",
              "stream","vip","work","party","date","racing","trade","bid",
              "men","accountant","science","faith","buzz","guru","rocks"]

BRAND_NAMES = ["paypal","amazon","google","facebook","apple","microsoft",
               "netflix","instagram","twitter","linkedin","bank","wellsfargo",
               "chase","citibank","bankofamerica","irs","fedex","ups","dhl"]

PHISH_KEYWORDS = ["login","verify","secure","account","update","confirm",
                  "suspended","unlock","alert","billing","invoice","password",
                  "credential","validate","authenticate","reset","recover",
                  "claim","winner","prize","bonus","urgent","important"]

MALICIOUS_PATTERNS = ["cmd=","exec=","eval(","../","shell","base64","rm+",
                       "wget+","curl+","DROP+TABLE","UNION+SELECT","<script"]

SHORTENERS = ["bit.ly","t.co","tinyurl.com","goo.gl","ow.ly","tiny.cc"]

def rand_str(n, chars=string.ascii_lowercase):
    return ''.join(random.choices(chars, k=n))

def rand_digit_str(n):
    return ''.join(random.choices(string.digits, k=n))

# ── Feature extractor ────────────────────────────────────────────────────────
def extract_features(url: str) -> dict:
    raw = url.strip()
    if not raw.startswith("http"):
        raw = "http://" + raw

    try:
        p = urlparse(raw)
    except Exception:
        return None

    hostname = (p.hostname or "").lower()
    path = p.path or ""
    query = p.query or ""
    full = raw.lower()
    parts = hostname.split(".")
    tld = parts[-1] if len(parts) >= 2 else ""
    base = parts[-2] if len(parts) >= 2 else ""

    def entropy(s):
        if not s: return 0
        freq = [s.count(c)/len(s) for c in set(s)]
        return -sum(f * math.log2(f) for f in freq if f > 0)

    # Count-based
    f = {}
    f["url_length"]          = len(raw)
    f["domain_length"]       = len(hostname)
    f["path_length"]         = len(path)
    f["num_dots"]            = raw.count(".")
    f["num_hyphens"]         = hostname.count("-")
    f["num_underscores"]     = raw.count("_")
    f["num_slashes"]         = raw.count("/")
    f["num_at"]              = raw.count("@")
    f["num_ampersand"]       = raw.count("&")
    f["num_equals"]          = raw.count("=")
    f["num_percent"]         = raw.count("%")
    f["num_question"]        = raw.count("?")
    f["num_hash"]            = raw.count("#")
    f["num_digits_domain"]   = sum(c.isdigit() for c in hostname)
    f["num_digits_url"]      = sum(c.isdigit() for c in raw)
    f["num_params"]          = len(query.split("&")) if query else 0
    f["subdomain_depth"]     = max(0, len(parts) - 2)
    f["tld_length"]          = len(tld)

    # Boolean flags (stored as int 0/1)
    f["is_https"]            = int(p.scheme == "https")
    f["is_ip"]               = int(bool(__import__('re').match(r'^\d+\.\d+\.\d+\.\d+$', hostname)))
    f["has_port"]            = int(bool(p.port))
    f["is_suspicious_tld"]   = int(tld in PHISH_TLDS)
    f["is_shortener"]        = int(hostname in SHORTENERS)
    f["has_at_symbol"]       = int("@" in raw)
    f["has_double_slash"]    = int("//" in path)
    f["has_hex_encoding"]    = int(bool(__import__('re').search(r'%[0-9a-f]{2}', raw, __import__('re').I)))
    f["has_punycode"]        = int("xn--" in hostname)
    f["consecutive_hyphens"] = int("--" in hostname)
    f["brand_in_subdomain"]  = int(any(b in hostname.replace(base+"."+tld,"") for b in BRAND_NAMES))
    f["brand_in_path"]       = int(any(b in path.lower() for b in BRAND_NAMES))
    f["has_phish_keyword"]   = int(any(k in full for k in PHISH_KEYWORDS))
    f["phish_keyword_count"] = sum(1 for k in PHISH_KEYWORDS if k in full)
    f["has_malicious_pat"]   = int(any(m in full for m in MALICIOUS_PATTERNS))
    f["digits_in_domain_ratio"] = f["num_digits_domain"] / max(len(hostname), 1)

    # Entropy (randomness measure)
    f["domain_entropy"]      = round(entropy(hostname), 4)
    f["path_entropy"]        = round(entropy(path), 4)
    f["url_entropy"]         = round(entropy(raw), 4)

    # Ratio features
    f["digit_to_letter_ratio"] = (f["num_digits_url"] / max(sum(c.isalpha() for c in raw), 1))
    f["special_char_ratio"]  = sum(1 for c in raw if not c.isalnum() and c not in "/:.-_?=&") / max(len(raw), 1)

    return f

# ── URL generators ───────────────────────────────────────────────────────────

def gen_legit_url():
    domain = random.choice(LEGIT_DOMAINS)
    path = random.choice(LEGIT_PATHS)
    scheme = "https" if random.random() < 0.95 else "http"
    return f"{scheme}://{domain}{path}"

def gen_phishing_url():
    strategy = random.randint(1, 8)

    if strategy == 1:
        # Brand + suspicious TLD
        brand = random.choice(BRAND_NAMES)
        kw = random.choice(PHISH_KEYWORDS)
        tld = random.choice(PHISH_TLDS)
        sub = random.choice(["www","secure","login","account","verify",""])
        sub_part = f"{sub}." if sub else ""
        path = f"/{kw}.php?token={rand_str(16)}&redirect=1"
        return f"http://{sub_part}{brand}-{kw}.{tld}{path}"

    elif strategy == 2:
        # Brand in subdomain + different base
        brand = random.choice(BRAND_NAMES)
        base = rand_str(random.randint(6, 12))
        tld = random.choice(PHISH_TLDS + SAFE_TLDS[:3])
        path = f"/{random.choice(PHISH_KEYWORDS)}/{rand_str(8)}"
        return f"http://{brand}.{base}.{tld}{path}"

    elif strategy == 3:
        # IP address based
        ip = f"{random.randint(1,254)}.{random.randint(0,254)}.{random.randint(0,254)}.{random.randint(1,254)}"
        path = f"/admin/{random.choice(PHISH_KEYWORDS)}.php?{rand_str(4)}={rand_str(16)}"
        return f"http://{ip}{path}"

    elif strategy == 4:
        # Digit substitution (typosquatting)
        brand = random.choice(["google","paypal","amazon","facebook","microsoft"])
        typo = brand.replace("o","0").replace("a","4").replace("e","3").replace("i","1")
        tld = random.choice(PHISH_TLDS)
        kw = random.choice(PHISH_KEYWORDS)
        return f"http://{typo}.{tld}/{kw}?verify=true&id={rand_digit_str(8)}"

    elif strategy == 5:
        # Long obfuscated URL with many params
        base = rand_str(random.randint(10, 20))
        tld = random.choice(PHISH_TLDS)
        params = "&".join([f"{rand_str(4)}={rand_str(8)}" for _ in range(random.randint(5,10))])
        kw = random.choice(PHISH_KEYWORDS)
        return f"http://{base}.{tld}/{kw}/redirect?{params}&token={rand_str(24)}"

    elif strategy == 6:
        # Malicious pattern injection
        domain = rand_str(random.randint(8, 14))
        tld = random.choice(PHISH_TLDS + SAFE_TLDS[:4])
        pattern = random.choice(MALICIOUS_PATTERNS)
        return f"http://{domain}.{tld}/admin?{pattern}{rand_str(12)}"

    elif strategy == 7:
        # URL shortener-like with redirect
        base = rand_str(random.randint(5, 10))
        tld = random.choice(PHISH_TLDS)
        path = "/" + rand_str(random.randint(6, 12), string.ascii_letters + string.digits)
        return f"http://{base}.{tld}{path}"

    else:
        # Deep subdomain + brand
        brand = random.choice(BRAND_NAMES)
        subs = ".".join([rand_str(random.randint(3,8)) for _ in range(random.randint(2,4))])
        tld = random.choice(PHISH_TLDS)
        return f"http://{brand}.{subs}.{tld}/{random.choice(PHISH_KEYWORDS)}?id={rand_digit_str(6)}"


# ── Generate dataset ─────────────────────────────────────────────────────────
def generate_dataset(n_legit=8000, n_phish=8000):
    records = []

    print(f"Generating {n_legit} legitimate URLs...")
    for _ in range(n_legit):
        url = gen_legit_url()
        feats = extract_features(url)
        if feats:
            feats["label"] = 0
            feats["url"] = url
            records.append(feats)

    print(f"Generating {n_phish} phishing URLs...")
    for _ in range(n_phish):
        url = gen_phishing_url()
        feats = extract_features(url)
        if feats:
            feats["label"] = 1
            feats["url"] = url
            records.append(feats)

    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Dataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    return df


if __name__ == "__main__":
    df = generate_dataset()
    # Save in the same folder as this script (works on Windows & Linux)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(script_dir, "url_dataset.csv")
    df.to_csv(out_path, index=False)
    print(f"Dataset saved → {out_path}")