npx create-next-app rag-chat --ts
npm i @xenova/transformers
npm i @supabase/supabase-js openai

curl -fsSL https://ollama.com/install.sh -o install_ollama.sh
bash install_ollama.sh
ollama run gemma:2b

need to run python embed_api.py

npm run dev