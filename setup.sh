#!/usr/bin/env bash
set -e

pip install -r requirements.txt
python -m spacy download ru_core_news_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

echo "Setup complete."
echo "Note: LanguageTool requires Java (sudo apt-get install default-jre)."
echo "      Grammar metrics will be zeros if Java is not installed."
