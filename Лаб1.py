import os
import re
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets import load_dataset, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

from tokenizers import BertWordPieceTokenizer
import sentencepiece as spm

from gensim.models import Word2Vec

import torch
from tokenizers import AddedToken
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

OUTPUT_DIR = Path("outputs_assignment_1")
OUTPUT_DIR.mkdir(exist_ok=True)

MAX_TEXTS_PER_DOMAIN = 5000
VOCAB_SIZE = 8000
MIN_WORD_FREQ = 2

TRAIN_CLASSIFIER_LIMIT = 5000
TEST_CLASSIFIER_LIMIT = 1500

MODEL_NAME = "xlm-roberta-base"
TOP_K_NEW_TOKENS = 1000
RUN_TRANSFORMER_TRAINING = True
MAX_LEN = 192

XLMR_TRAIN_LIMIT = 500
XLMR_TEST_LIMIT = 200
XLMR_EPOCHS = 1

print("Output folder:", OUTPUT_DIR.resolve())


def simple_word_tokenize(text: str):
    """Розбиває текст на слова, цифри і пунктуацію. Це word-level baseline."""
    if text is None:
        return []

    text = str(text).lower()

    return re.findall(
        r"[а-щьюяґєіїa-z0-9]+|[^\s]",
        text,
        flags=re.IGNORECASE
    )


def sentence_split(text: str):
    """Ділить текст на речення."""
    if text is None:
        return []

    parts = re.split(r"(?<=[.!?…])\s+", str(text))

    return [p.strip() for p in parts if len(p.strip()) > 0]


def find_text_column(ds):
    """Шукає текстову колонку в датасеті."""
    sample = ds.select(range(min(200, len(ds))))
    candidates = []

    for col in sample.column_names:
        values = [x for x in sample[col] if isinstance(x, str)]

        if not values:
            continue

        avg_len = np.mean([len(x) for x in values])

        if avg_len > 20:
            candidates.append((col, avg_len))

    if not candidates:
        raise ValueError(f"Не знайшов текстову колонку. Колонки: {sample.column_names}")

    candidates.sort(key=lambda x: x[1], reverse=True)

    return candidates[0][0]


def find_label_column(ds):
    """Шукає колонку з класами."""
    preferred = ["label", "labels", "sentiment", "class", "target", "rating", "stars"]

    for col in preferred:
        if col in ds.column_names:
            return col

    sample = ds.select(range(min(1000, len(ds))))
    text_col = find_text_column(ds)

    for col in sample.column_names:
        if col == text_col:
            continue

        vals = [x for x in sample[col] if x is not None]

        if not vals:
            continue

        unique = set(vals)

        if 2 <= len(unique) <= 20:
            return col

    raise ValueError(f"Не знайшов label-колонку. Колонки: {ds.column_names}")


def load_hf_texts(dataset_name, domain_name, split="train", max_texts=5000, text_column=None):
    """Завантажує тексти з Hugging Face."""
    ds = load_dataset(dataset_name, split=split)

    if text_column is None:
        text_column = find_text_column(ds)

    texts = []

    for row in ds:
        txt = row.get(text_column)

        if isinstance(txt, str) and len(txt.strip()) > 20:
            texts.append(txt.strip())

        if len(texts) >= max_texts:
            break

    print(f"{domain_name}: loaded {len(texts)} texts from {dataset_name}, column={text_column}")

    return pd.DataFrame({
        "domain": domain_name,
        "text": texts
    })


def save_text_file(texts, path):
    """Зберігає список текстів у txt-файл."""
    path = Path(path)

    with path.open("w", encoding="utf-8") as f:
        for t in texts:
            t = str(t).replace("\n", " ").strip()

            if t:
                f.write(t + "\n")

    return path


domain_dfs = []

try:
    domain_dfs.append(
        load_hf_texts(
            "KSE-RESEARCH-Group/UAReviews",
            domain_name="reviews",
            split="train",
            max_texts=MAX_TEXTS_PER_DOMAIN
        )
    )
except Exception as e:
    print("UAReviews loading error:", repr(e))

try:
    domain_dfs.append(
        load_hf_texts(
            "lang-uk/malyuk",
            domain_name="literature",
            split="train",
            max_texts=MAX_TEXTS_PER_DOMAIN
        )
    )
except Exception as e:
    print("Malyuk loading error:", repr(e))

if len(domain_dfs) < 2:
    raise RuntimeError(
        "Потрібно мінімум 2 домени. Замінити датасети або завантажити свої тексти."
    )

df_texts = pd.concat(domain_dfs, ignore_index=True)
df_texts = df_texts.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

print(df_texts["domain"].value_counts())
print(df_texts.head())


train_parts = []
test_parts = []

for domain, part in df_texts.groupby("domain"):
    tr, te = train_test_split(
        part,
        test_size=0.2,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    train_parts.append(tr)
    test_parts.append(te)

df_train = pd.concat(train_parts, ignore_index=True)
df_test = pd.concat(test_parts, ignore_index=True)

train_texts = df_train["text"].tolist()
test_texts = df_test["text"].tolist()

print("Train size:", len(df_train))
print("Test size:", len(df_test))
print("Train domains:")
print(df_train["domain"].value_counts())
print("Test domains:")
print(df_test["domain"].value_counts())

train_file = save_text_file(train_texts, OUTPUT_DIR / "tokenizer_train_text.txt")
test_file = save_text_file(test_texts, OUTPUT_DIR / "tokenizer_test_text.txt")

print("Saved:", train_file, test_file)


train_word_counter = Counter()

for text in train_texts:
    train_word_counter.update(simple_word_tokenize(text))

word_vocab = {w for w, c in train_word_counter.items() if c >= MIN_WORD_FREQ}

print("Word-level vocab size:", len(word_vocab))
print("Most common:", train_word_counter.most_common(20))


wp_dir = OUTPUT_DIR / "wordpiece"
wp_dir.mkdir(exist_ok=True)

wordpiece_tokenizer = BertWordPieceTokenizer(
    clean_text=True,
    handle_chinese_chars=False,
    strip_accents=False,
    lowercase=False
)

wordpiece_tokenizer.train(
    files=[str(train_file)],
    vocab_size=VOCAB_SIZE,
    min_frequency=MIN_WORD_FREQ,
    special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
)

wordpiece_tokenizer.save_model(str(wp_dir))

print("Saved WordPiece tokenizer to:", wp_dir)


sp_unigram_prefix = str(OUTPUT_DIR / "sp_unigram")

spm.SentencePieceTrainer.Train(
    input=str(train_file),
    model_prefix=sp_unigram_prefix,
    vocab_size=VOCAB_SIZE,
    model_type="unigram",
    character_coverage=0.9995,
    normalization_rule_name="identity",
    unk_id=0,
    pad_id=1,
    bos_id=2,
    eos_id=3,
    user_defined_symbols=[],
    hard_vocab_limit=False
)

sp_unigram = spm.SentencePieceProcessor()
sp_unigram.load(sp_unigram_prefix + ".model")

print("Saved SentencePiece Unigram:", sp_unigram_prefix + ".model")


sp_bpe_prefix = str(OUTPUT_DIR / "sp_bpe")

spm.SentencePieceTrainer.Train(
    input=str(train_file),
    model_prefix=sp_bpe_prefix,
    vocab_size=VOCAB_SIZE,
    model_type="bpe",
    character_coverage=0.9995,
    normalization_rule_name="identity",
    unk_id=0,
    pad_id=1,
    bos_id=2,
    eos_id=3,
    user_defined_symbols=[],
    hard_vocab_limit=False
)

sp_bpe = spm.SentencePieceProcessor()
sp_bpe.load(sp_bpe_prefix + ".model")

print("Saved SentencePiece BPE:", sp_bpe_prefix + ".model")


def encode_word_level(text):
    """Кодує текст через word-level baseline."""
    tokens = simple_word_tokenize(text)
    unk_count = sum(1 for t in tokens if t not in word_vocab)

    return tokens, unk_count


def encode_wordpiece(text):
    """Кодує текст через WordPiece."""
    enc = wordpiece_tokenizer.encode(str(text))
    tokens = enc.tokens
    unk_count = sum(1 for t in tokens if t == "[UNK]")

    return tokens, unk_count


def encode_sp_unigram(text):
    """Кодує текст через SentencePiece Unigram."""
    tokens = sp_unigram.encode(str(text), out_type=str)
    unk_count = sum(1 for t in tokens if t == "<unk>")

    return tokens, unk_count


def encode_sp_bpe(text):
    """Кодує текст через SentencePiece BPE."""
    tokens = sp_bpe.encode(str(text), out_type=str)
    unk_count = sum(1 for t in tokens if t == "<unk>")

    return tokens, unk_count


TOKENIZERS = {
    "word_level": encode_word_level,
    "wordpiece": encode_wordpiece,
    "sp_unigram": encode_sp_unigram,
    "sp_bpe": encode_sp_bpe,
}


def compute_tokenizer_metrics(df_eval):
    """Рахує метрики токенізаторів по кожному домену."""
    rows = []

    for domain, part in df_eval.groupby("domain"):
        for tok_name, encode_fn in TOKENIZERS.items():
            total_words = 0
            total_chars = 0
            total_tokens = 0
            total_unk = 0

            sentence_token_lengths = []
            sentence_word_lengths = []

            for text in part["text"].tolist():
                words = simple_word_tokenize(text)

                if not words:
                    continue

                tokens, unk_count = encode_fn(text)

                total_words += len(words)
                total_chars += max(1, len(str(text)))
                total_tokens += len(tokens)
                total_unk += unk_count

                for sent in sentence_split(text):
                    sent_words = simple_word_tokenize(sent)
                    sent_tokens, _ = encode_fn(sent)

                    if sent_words:
                        sentence_word_lengths.append(len(sent_words))
                        sentence_token_lengths.append(len(sent_tokens))

            avg_word_sent_len = np.mean(sentence_word_lengths) if sentence_word_lengths else np.nan
            avg_tok_sent_len = np.mean(sentence_token_lengths) if sentence_token_lengths else np.nan

            rows.append({
                "domain": domain,
                "tokenizer": tok_name,
                "total_words": total_words,
                "total_tokens": total_tokens,
                "fertility_per_word": total_tokens / max(1, total_words),
                "tokens_per_char": total_tokens / max(1, total_chars),
                "avg_tokens_per_sentence": avg_tok_sent_len,
                "avg_words_per_sentence": avg_word_sent_len,
                "compression_vs_word_baseline": avg_tok_sent_len / max(1e-9, avg_word_sent_len),
                "unknown_rate": total_unk / max(1, total_tokens),
            })

    return pd.DataFrame(rows)


metrics_df = compute_tokenizer_metrics(df_test)
metrics_df = metrics_df.sort_values(["domain", "fertility_per_word"])

print(metrics_df)

metrics_df.to_csv(OUTPUT_DIR / "tokenizer_metrics.csv", index=False)

print("Saved:", OUTPUT_DIR / "tokenizer_metrics.csv")


pivot_fertility = metrics_df.pivot(
    index="domain",
    columns="tokenizer",
    values="fertility_per_word"
)

ax = pivot_fertility.plot(kind="bar", figsize=(10, 5))
ax.set_title("Tokenizer fertility: average tokens per word")
ax.set_ylabel("tokens per word")
ax.set_xlabel("domain")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_fertility_per_word.png", dpi=160)
plt.close()


pivot_seq_len = metrics_df.pivot(
    index="domain",
    columns="tokenizer",
    values="avg_tokens_per_sentence"
)

ax = pivot_seq_len.plot(kind="bar", figsize=(10, 5))
ax.set_title("Average tokenized sequence length")
ax.set_ylabel("tokens per sentence")
ax.set_xlabel("domain")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_avg_tokens_per_sentence.png", dpi=160)
plt.close()

print("Saved plots to:", OUTPUT_DIR.resolve())


w2v_sentences = []

for text in train_texts:
    for sent in sentence_split(text):
        toks = [
            t for t in simple_word_tokenize(sent)
            if re.search(r"[а-щьюяґєіїa-z]", t, flags=re.IGNORECASE)
        ]

        if len(toks) >= 3:
            w2v_sentences.append(toks)

print("Word2Vec training sentences:", len(w2v_sentences))
print("Example:", w2v_sentences[0][:20] if w2v_sentences else None)

w2v_model = Word2Vec(
    sentences=w2v_sentences,
    vector_size=100,
    window=5,
    min_count=3,
    workers=4,
    sg=1,
    negative=10,
    epochs=5,
    seed=RANDOM_STATE
)

w2v_path = OUTPUT_DIR / "word2vec_uk.model"
w2v_model.save(str(w2v_path))

print("Saved Word2Vec model:", w2v_path)
print("Vocabulary size:", len(w2v_model.wv))


query_words = ["київ", "україна", "добрий", "поганий", "книга", "ціна", "дитина", "робота"]

neighbors_rows = []

for q in query_words:
    if q not in w2v_model.wv:
        neighbors_rows.append({
            "query": q,
            "neighbors": "WORD_NOT_IN_VOCAB"
        })
        continue

    neighbors = w2v_model.wv.most_similar(q, topn=10)
    neighbors_str = ", ".join([f"{w} ({score:.3f})" for w, score in neighbors])

    neighbors_rows.append({
        "query": q,
        "neighbors": neighbors_str
    })

neighbors_df = pd.DataFrame(neighbors_rows)

print(neighbors_df)

neighbors_df.to_csv(OUTPUT_DIR / "word2vec_neighbors.csv", index=False)

print("Saved:", OUTPUT_DIR / "word2vec_neighbors.csv")


analogies = [
    ("чоловік", "жінка", "король", "королева"),
    ("київ", "україна", "варшава", "польща"),
]

analogy_rows = []

for a, a_star, b, expected in analogies:
    needed = [a, a_star, b, expected]

    if not all(x in w2v_model.wv for x in needed):
        analogy_rows.append({
            "a": a,
            "a*": a_star,
            "b": b,
            "expected": expected,
            "predicted": "SKIPPED_NOT_ALL_WORDS_IN_VOCAB"
        })
        continue

    pred = w2v_model.wv.most_similar(
        positive=[b, a_star],
        negative=[a],
        topn=5
    )

    analogy_rows.append({
        "a": a,
        "a*": a_star,
        "b": b,
        "expected": expected,
        "predicted": pred[0][0],
        "top5": pred
    })

analogy_df = pd.DataFrame(analogy_rows)

print(analogy_df)

analogy_df.to_csv(OUTPUT_DIR / "word2vec_analogies.csv", index=False)

print("Saved:", OUTPUT_DIR / "word2vec_analogies.csv")


def load_classification_dataset(dataset_name="KSE-RESEARCH-Group/UAReviews", split="train"):
    """Завантажує датасет для класифікації."""
    ds = load_dataset(dataset_name, split=split)

    text_col = find_text_column(ds)
    label_col = find_label_column(ds)

    rows = []

    for row in ds:
        txt = row.get(text_col)
        lab = row.get(label_col)

        if isinstance(txt, str) and len(txt.strip()) > 10 and lab is not None:
            rows.append({
                "text": txt.strip(),
                "label": lab
            })

    df = pd.DataFrame(rows)

    print("Classification dataset:", dataset_name)
    print("Text column:", text_col, "Label column:", label_col)
    print("Shape:", df.shape)
    print("Labels:", df["label"].value_counts().head(20).to_dict())

    return df


clf_df = load_classification_dataset()
clf_df = clf_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

if len(clf_df) > TRAIN_CLASSIFIER_LIMIT + TEST_CLASSIFIER_LIMIT:
    clf_df = clf_df.head(TRAIN_CLASSIFIER_LIMIT + TEST_CLASSIFIER_LIMIT)

train_df, test_df = train_test_split(
    clf_df,
    test_size=min(TEST_CLASSIFIER_LIMIT, int(0.25 * len(clf_df))),
    random_state=RANDOM_STATE,
    stratify=clf_df["label"] if clf_df["label"].nunique() > 1 else None
)

print("Train:", train_df.shape, "Test:", test_df.shape)


def average_w2v_vector(text, model, vector_size=100):
    """Перетворює текст в один вектор через середнє word2vec-векторів."""
    toks = simple_word_tokenize(text)
    vectors = [model.wv[t] for t in toks if t in model.wv]

    if not vectors:
        return np.zeros(vector_size, dtype=np.float32)

    return np.mean(vectors, axis=0)


X_train_avg = np.vstack([
    average_w2v_vector(t, w2v_model, 100)
    for t in train_df["text"]
])

X_test_avg = np.vstack([
    average_w2v_vector(t, w2v_model, 100)
    for t in test_df["text"]
])

y_train = train_df["label"].values
y_test = test_df["label"].values

clf = LogisticRegression(max_iter=2000)
clf.fit(X_train_avg, y_train)

pred = clf.predict(X_test_avg)

static_results = {
    "method": "word2vec_average_pooling_logreg",
    "accuracy": accuracy_score(y_test, pred),
    "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0)
}

print(static_results)
print(classification_report(y_test, pred, zero_division=0))

pd.DataFrame([static_results]).to_csv(
    OUTPUT_DIR / "static_embedding_classifier_metrics.csv",
    index=False
)

print("Saved:", OUTPUT_DIR / "static_embedding_classifier_metrics.csv")


tfidf = TfidfVectorizer(
    tokenizer=simple_word_tokenize,
    lowercase=False,
    min_df=2,
    max_features=50000,
    token_pattern=None
)

tfidf.fit(train_df["text"])

idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))


def tfidf_weighted_w2v_vector(text, model, idf_dict, vector_size=100):
    """Робить вектор тексту через word2vec з TF-IDF вагами."""
    toks = simple_word_tokenize(text)
    vectors = []
    weights = []

    for t in toks:
        if t in model.wv:
            vectors.append(model.wv[t])
            weights.append(idf_dict.get(t, 1.0))

    if not vectors:
        return np.zeros(vector_size, dtype=np.float32)

    vectors = np.vstack(vectors)
    weights = np.array(weights, dtype=np.float32)

    return np.average(vectors, axis=0, weights=weights)


X_train_tfidf = np.vstack([
    tfidf_weighted_w2v_vector(t, w2v_model, idf, 100)
    for t in train_df["text"]
])

X_test_tfidf = np.vstack([
    tfidf_weighted_w2v_vector(t, w2v_model, idf, 100)
    for t in test_df["text"]
])

clf_tfidf = LogisticRegression(max_iter=2000)
clf_tfidf.fit(X_train_tfidf, y_train)

pred_tfidf = clf_tfidf.predict(X_test_tfidf)

static_tfidf_results = {
    "method": "word2vec_tfidf_weighted_pooling_logreg",
    "accuracy": accuracy_score(y_test, pred_tfidf),
    "macro_f1": f1_score(y_test, pred_tfidf, average="macro", zero_division=0)
}

print(static_tfidf_results)
print(classification_report(y_test, pred_tfidf, zero_division=0))

pd.DataFrame([static_results, static_tfidf_results]).to_csv(
    OUTPUT_DIR / "static_embedding_classifier_metrics.csv",
    index=False
)

print("Saved:", OUTPUT_DIR / "static_embedding_classifier_metrics.csv")


device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)


def compute_hf_tokenizer_fertility(tokenizer, df_eval, max_texts_per_domain=1000):
    """Рахує fertility для Hugging Face tokenizer по кожному домену."""
    rows = []

    for domain, part in df_eval.groupby("domain"):
        part = part.head(max_texts_per_domain)

        total_words = 0
        total_tokens = 0
        sent_lengths = []

        for text in part["text"].tolist():
            words = simple_word_tokenize(text)

            if not words:
                continue

            enc = tokenizer(str(text), add_special_tokens=False)
            n_tokens = len(enc["input_ids"])

            total_words += len(words)
            total_tokens += n_tokens

            for sent in sentence_split(text):
                sent_enc = tokenizer(sent, add_special_tokens=False)
                sent_lengths.append(len(sent_enc["input_ids"]))

        rows.append({
            "domain": domain,
            "tokenizer": tokenizer.name_or_path,
            "total_words": total_words,
            "total_tokens": total_tokens,
            "fertility_per_word": total_tokens / max(1, total_words),
            "avg_tokens_per_sentence": np.mean(sent_lengths) if sent_lengths else np.nan
        })

    return pd.DataFrame(rows)


base_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
base_fertility = compute_hf_tokenizer_fertility(base_tokenizer, df_test)
base_fertility["variant"] = "baseline_xlmr"

print(base_fertility)


def get_candidate_new_tokens(texts, tokenizer, top_k=1000, min_freq=5):
    """Шукає часті українські слова, які XLM-R розбиває на кілька pieces."""
    word_counts = Counter()

    for text in texts:
        for w in simple_word_tokenize(text):
            if len(w) >= 4 and re.search(r"[а-щьюяґєії]", w, flags=re.IGNORECASE):
                word_counts[w] += 1

    candidates = []

    for word, freq in word_counts.most_common():
        if freq < min_freq:
            break

        pieces = tokenizer.tokenize(word)

        if len(pieces) >= 2:
            candidates.append((word, freq, len(pieces), pieces))

        if len(candidates) >= top_k:
            break

    return candidates


candidates = get_candidate_new_tokens(
    train_texts,
    base_tokenizer,
    top_k=TOP_K_NEW_TOKENS,
    min_freq=5
)

candidate_df = pd.DataFrame(
    candidates,
    columns=["token", "freq", "old_piece_count", "old_pieces"]
)

print(candidate_df.head(30))

candidate_df.to_csv(OUTPUT_DIR / "xlmr_new_token_candidates.csv", index=False)

print("Candidates:", len(candidate_df))
print("Saved:", OUTPUT_DIR / "xlmr_new_token_candidates.csv")


def build_augmented_tokenizer_and_model(model_name, new_token_strings, num_labels):
    """Додає нові токени в tokenizer і задає embeddings через середнє старих pieces."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels
    )

    old_input_embeddings = model.get_input_embeddings().weight.data.clone()

    old_piece_ids = {}

    for token in new_token_strings:
        ids = tokenizer(token, add_special_tokens=False)["input_ids"]
        ids = [i for i in ids if i < old_input_embeddings.shape[0]]
        old_piece_ids[token] = ids

    added_tokens = [
        AddedToken(t, single_word=True, lstrip=False, rstrip=False, normalized=True)
        for t in new_token_strings
    ]

    n_added = tokenizer.add_tokens(added_tokens)

    model.resize_token_embeddings(len(tokenizer))

    new_emb = model.get_input_embeddings().weight.data

    for token in new_token_strings:
        new_id = tokenizer.convert_tokens_to_ids(token)
        ids = old_piece_ids.get(token, [])

        if ids and new_id is not None and new_id >= 0:
            new_emb[new_id] = old_input_embeddings[ids].mean(dim=0)

    print(f"Added {n_added} new tokens")

    return tokenizer, model


new_token_strings = candidate_df["token"].head(TOP_K_NEW_TOKENS).tolist()

num_labels = int(clf_df["label"].nunique()) if "clf_df" in globals() else 2

aug_tokenizer, aug_model = build_augmented_tokenizer_and_model(
    MODEL_NAME,
    new_token_strings,
    num_labels=num_labels
)

aug_fertility = compute_hf_tokenizer_fertility(aug_tokenizer, df_test)
aug_fertility["variant"] = "augmented_xlmr"

fertility_transfer_df = pd.concat([base_fertility, aug_fertility], ignore_index=True)

print(fertility_transfer_df)

fertility_transfer_df.to_csv(
    OUTPUT_DIR / "tokenizer_transfer_fertility.csv",
    index=False
)

print("Saved:", OUTPUT_DIR / "tokenizer_transfer_fertility.csv")


pivot_transfer = fertility_transfer_df.pivot(
    index="domain",
    columns="variant",
    values="fertility_per_word"
)

ax = pivot_transfer.plot(kind="bar", figsize=(8, 5))
ax.set_title("XLM-R fertility before vs after vocabulary augmentation")
ax.set_ylabel("tokens per word")
ax.set_xlabel("domain")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_xlmr_fertility_before_after.png", dpi=160)
plt.close()

print("Saved plot:", OUTPUT_DIR / "plot_xlmr_fertility_before_after.png")


def make_hf_dataset(df, tokenizer, label_to_id):
    """Перетворює DataFrame у Hugging Face Dataset."""
    texts = df["text"].tolist()
    labels = [label_to_id[x] for x in df["label"].tolist()]

    enc = tokenizer(
        texts,
        truncation=True,
        max_length=MAX_LEN,
        padding=False
    )

    return Dataset.from_dict({
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels
    })


def freeze_base_encoder(model):
    """Заморожує encoder, щоб швидше навчався тільки classification head."""
    base_prefix = getattr(model, "base_model_prefix", None)

    if base_prefix and hasattr(model, base_prefix):
        base = getattr(model, base_prefix)

        for p in base.parameters():
            p.requires_grad = False
    else:
        for name, p in model.named_parameters():
            if "classifier" not in name and "score" not in name:
                p.requires_grad = False


def make_training_args(variant_name):
    """TrainingArguments з fallback для різних версій transformers."""
    common_kwargs = {
        "output_dir": str(OUTPUT_DIR / f"trainer_{variant_name}"),
        "save_strategy": "no",
        "learning_rate": 2e-4,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 16,
        "num_train_epochs": XLMR_EPOCHS,
        "weight_decay": 0.01,
        "logging_steps": 25,
        "report_to": [],
        "seed": RANDOM_STATE
    }

    try:
        return TrainingArguments(
            **common_kwargs,
            eval_strategy="epoch"
        )
    except TypeError:
        return TrainingArguments(
            **common_kwargs,
            evaluation_strategy="epoch"
        )


def train_eval_transformer_variant(tokenizer, model, train_df, test_df, variant_name, label_values):
    """Навчає XLM-R класифікатор і повертає accuracy, macro-F1 та loss."""
    label_to_id = {lab: i for i, lab in enumerate(label_values)}

    train_small = train_df[train_df["label"].isin(label_to_id)].copy()
    test_small = test_df[test_df["label"].isin(label_to_id)].copy()

    train_dataset = make_hf_dataset(train_small, tokenizer, label_to_id)
    test_dataset = make_hf_dataset(test_small, tokenizer, label_to_id)

    freeze_base_encoder(model)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)

        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0)
        }

    args = make_training_args(variant_name)

    trainer_kwargs = {
        "model": model,
        "args": args,
        "train_dataset": train_dataset,
        "eval_dataset": test_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics
    }

    try:
        trainer = Trainer(
            **trainer_kwargs,
            processing_class=tokenizer
        )
    except TypeError:
        trainer = Trainer(
            **trainer_kwargs
        )

    trainer.train()
    metrics = trainer.evaluate()

    return {
        "variant": variant_name,
        "accuracy": metrics.get("eval_accuracy"),
        "macro_f1": metrics.get("eval_macro_f1"),
        "eval_loss": metrics.get("eval_loss")
    }


if RUN_TRANSFORMER_TRAINING:
    label_values = sorted(clf_df["label"].unique().tolist())

    train_tf, test_tf = train_test_split(
        clf_df,
        test_size=min(400, int(0.25 * len(clf_df))),
        random_state=RANDOM_STATE,
        stratify=clf_df["label"] if clf_df["label"].nunique() > 1 else None
    )

    train_tf = train_tf.head(XLMR_TRAIN_LIMIT)
    test_tf = test_tf.head(XLMR_TEST_LIMIT)

    print("XLM-R train size:", len(train_tf))
    print("XLM-R test size:", len(test_tf))

    baseline_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    baseline_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_values)
    )

    baseline_result = train_eval_transformer_variant(
        baseline_tokenizer,
        baseline_model,
        train_tf,
        test_tf,
        "baseline_xlmr",
        label_values
    )

    augmented_tokenizer, augmented_model = build_augmented_tokenizer_and_model(
        MODEL_NAME,
        new_token_strings,
        num_labels=len(label_values)
    )
    git - -version
    augmented_result = train_eval_transformer_variant(
        augmented_tokenizer,
        augmented_model,
        train_tf,
        test_tf,
        "augmented_xlmr",
        label_values
    )

    transformer_results_df = pd.DataFrame([baseline_result, augmented_result])

    print(transformer_results_df)

    transformer_results_df.to_csv(
        OUTPUT_DIR / "transformer_downstream_metrics.csv",
        index=False
    )

    print("Saved:", OUTPUT_DIR / "transformer_downstream_metrics.csv")
else:
    print("RUN_TRANSFORMER_TRAINING=False, тому downstream benchmark для XLM-R пропущено.")
    print("Для повної таблиці постав RUN_TRANSFORMER_TRAINING=True і перезапусти цю частину.")


summary_files = sorted([p.name for p in OUTPUT_DIR.glob("*")])

print("Generated files:")

for name in summary_files:
    print("-", name)