import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
import os
import json
from openai import OpenAI
from dotenv import load_dotenv
import time

# --- CONFIG ---
st.set_page_config(page_title="Fiscal AI (Demo)", layout="wide")
load_dotenv()

# Vérification de la clé API pour Streamlit Cloud
if "OPENAI_API_KEY" in st.secrets:
    api_key = st.secrets["OPENAI_API_KEY"]
else:
    api_key = os.environ.get("OPENAI_API_KEY")

if not api_key:
    st.error("🚨 Clé API manquante. Configurez les 'Secrets' sur Streamlit Cloud.")
    st.stop()

client = OpenAI(api_key=api_key)

# --- AUTO-CONSTRUCTION DE LA BASE (Le hack pour le Cloud) ---
def initialize_database():
    """Construit la base vectorielle si elle n'existe pas encore sur le serveur."""
    db_path = "./fiscal_db"
    
    # Si la base n'existe pas, on la crée
    if not os.path.exists(db_path) or not os.listdir(db_path):
        with st.spinner("⚙️ Initialisation de la base de connaissances fiscale (Première fois)..."):
            try:
                # 1. Connexion (crée le dossier)
                chroma_client = chromadb.PersistentClient(path=db_path)
                openai_ef = embedding_functions.OpenAIEmbeddingFunction(
                    api_key=api_key,
                    model_name="text-embedding-3-small"
                )
                
                # 2. Création collection
                collection = chroma_client.get_or_create_collection(
                    name="loi_maroc_v2", 
                    embedding_function=openai_ef
                )
                
                # 3. Chargement du JSON
                if not os.path.exists("cgi_is_tva.json"):
                    st.error("❌ Fichier 'cgi_is_tva.json' introuvable. Veuillez l'uploader sur GitHub.")
                    st.stop()
                    
                with open("cgi_is_tva.json", "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                # 4. Préparation des données
                documents = []
                metadatas = []
                ids = []
                
                for idx, item in enumerate(data):
                    # Gestion de l'année fiscale (Retro-compatibilité)
                    annee = item.get("annee_fiscale", 2025) 
                    
                    documents.append(item["content"])
                    metadatas.append({
                        "id": item["id"], 
                        "content": item["content"][:200], # Petit aperçu
                        "annee_fiscale": annee,
                        "instruction_ia": item.get("instruction_ia", "")
                    })
                    ids.append(f"{item['id']}_{idx}")
                
                # 5. Injection (Batch)
                batch_size = 100
                total_docs = len(documents)
                progress_bar = st.progress(0)
                
                for i in range(0, total_docs, batch_size):
                    end = min(i + batch_size, total_docs)
                    collection.add(
                        documents=documents[i:end],
                        metadatas=metadatas[i:end],
                        ids=ids[i:end]
                    )
                    progress_bar.progress(end / total_docs)
                
                progress_bar.empty()
                st.toast("Base de données construite avec succès ! 🚀", icon="✅")
                
            except Exception as e:
                st.error(f"Erreur critique lors de la construction de la DB : {e}")
                st.stop()

# Lance l'initialisation au démarrage
initialize_database()

# --- CONNEXION STANDARD ---
@st.cache_resource
def get_vector_collection():
    try:
        chroma_client = chromadb.PersistentClient(path="./fiscal_db")
        openai_ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=api_key,
            model_name="text-embedding-3-small"
        )
        return chroma_client.get_collection(name="loi_maroc_v2", embedding_function=openai_ef)
    except Exception as e:
        st.error(f"Erreur connexion base vectorielle : {e}")
        return None

collection = get_vector_collection()

# --- LES OUTILS AGENTIQUES ---
def outil_calcul_is(benefice, annee):
    """Simulateur IS selon l'année."""
    benefice = float(benefice)
    if annee == 2024:
        # Barème Progressif 2024 (Simplifié)
        if benefice <= 300000:
            impot = benefice * 0.10
            details = "Barème 2024 (10%)"
        else:
            impot = (300000 * 0.10) + ((benefice - 300000) * 0.20)
            details = "Barème 2024 (Progressif 10%/20%)"
    elif annee == 2025:
        # Taux Proportionnel 2025 (Hypothèse)
        impot = benefice * 0.20
        details = "Loi 2025 (Taux Proportionnel 20%)"
    else:
        return json.dumps({"erreur": "Année non supportée."})

    return json.dumps({
        "annee": annee,
        "benefice": benefice,
        "impot_total": impot,
        "methode": details
    })

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "outil_calcul_is",
            "description": "Calcule l'IS selon l'année. Utiliser pour tout calcul d'impôt société.",
            "parameters": {
                "type": "object",
                "properties": {
                    "benefice": {"type": "number"},
                    "annee": {"type": "integer"},
                },
                "required": ["benefice", "annee"],
            },
        },
    }
]

# --- INTERFACE CHAT ---
st.title("👨‍⚖️ Expert Fiscal AI (Demo SaaS)")
st.caption("Architecture: Agentic ReAct • Base: CGI Maroc 2025 • Moteur: GPT-4o-mini")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Bonjour. Je suis configuré pour l'exercice 2025, mais je peux remonter à 2024. Quelle est votre situation ?"}]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ex: Calcule l'IS sur 600.000 DH pour 2025"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 1. Recherche Contexte
    try:
        results = collection.query(query_texts=[prompt], n_results=3)
        context_text = ""
        if results and results['metadatas']:
            for meta in results['metadatas'][0]:
                context_text += f"ARTICLE (Annee {meta.get('annee_fiscale')}): {meta.get('content')}\nINSTRUCTION: {meta.get('instruction_ia')}\n---\n"
    except Exception as e:
        context_text = "Pas de contexte disponible (Erreur DB)."

    # 2. Appel Agent
    messages_payload = [
        {"role": "system", "content": f"Tu es un expert fiscal. Utilise tes outils de calcul si nécessaire. Sinon, base-toi sur ce contexte juridique : {context_text}"},
        {"role": "user", "content": prompt}
    ]

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages_payload,
        tools=tools_schema,
        tool_choice="auto" 
    )

    msg_response = completion.choices[0].message

    # 3. Exécution Outils
    if msg_response.tool_calls:
        tool_call = msg_response.tool_calls[0]
        args = json.loads(tool_call.function.arguments)
        
        with st.chat_message("assistant"):
            st.info(f"⚙️ Activation du module de calcul ({args.get('annee')})...")
        
        if tool_call.function.name == "outil_calcul_is":
            resultat = outil_calcul_is(args["benefice"], args["annee"])
            
            messages_payload.append(msg_response)
            messages_payload.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": resultat
            })
            
            final_resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages_payload
            )
            final_content = final_resp.choices[0].message.content
    else:
        final_content = msg_response.content

    with st.chat_message("assistant"):
        st.markdown(final_content)
    
    st.session_state.messages.append({"role": "assistant", "content": final_content})