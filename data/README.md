# Data

Review data is **not** committed. This project uses the public
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) dataset (McAuley Lab, UC San Diego),
category **Home_and_Kitchen**.

| File | Where from | Size |
|---|---|---|
| `Home_and_Kitchen.jsonl` | Reviews file for the category on the dataset site | ~10.7 GB |
| `meta_Home_and_Kitchen.jsonl` | Item metadata (optional, adds product titles) | several GB |

Build the product-scoped subset the app and evaluation use:

```bash
python scripts/build_subset.py \
    --full data/Home_and_Kitchen.jsonl \
    --meta data/meta_Home_and_Kitchen.jsonl \
    --out  data/home_kitchen_products.jsonl
```

The script makes two streaming passes, so memory stays flat whatever the file size:

1. count reviews per `parent_asin`
2. sample products across the popularity range and keep 50–400 reviews each

Each record keeps the review ID, product ASIN, rating, title and text, which is what makes citations possible.
Defaults are in `review_qa/config.py` and can be overridden with `REVIEWQA_*` environment variables.

**No GPU or big download?** The test suite runs without any data (`pytest`).
