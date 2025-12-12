import torch
import numpy as np
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity

class ColdStartService:
    def __init__(self, embedding_path, metadata_path):
        print("🚀 Initializing Cold-Start Service (ID Only)...")
        
        # 1. LOAD AI BRAIN
        try:
            emb_data = torch.load(embedding_path, map_location='cpu', weights_only=False)
            self.course_embeddings = emb_data['course_embedding'].numpy()
            self.course_to_idx = emb_data['course_mapping'] 
            self.idx_to_course = {v: k for k, v in emb_data['course_mapping'].items()}
            print(f"   🧠 Embeddings loaded: {len(self.course_to_idx)} items.")
        except Exception as e:
            print(f"   ❌ Error loading embeddings: {e}")
            raise

        # 2. LOAD METADATA
        try:
            meta_data = torch.load(metadata_path, map_location='cpu', weights_only=False)
            self.popularity_index = meta_data.get('popularity', {})
            self.allergy_index = meta_data.get('allergy_index', {})
            self.tag_index = meta_data.get('tag_index', {})
            self.metadata_index = meta_data.get('metadata_index', {})
            print(f"   🛡️ Metadata loaded.")
        except Exception as e:
            print(f"   ❌ Error loading metadata: {e}")
            raise

        print("✅ Service Ready!")

    def _get_unsafe_ids(self, allergies):
        unsafe_ids = set()
        for alg in allergies:
            alg_clean = alg.strip().lower()
            if alg_clean in self.allergy_index:
                unsafe_ids.update(self.allergy_index[alg_clean])
        return unsafe_ids

    def _format_result(self, item_id, score, additional_info=None):
        return {
            "id": int(item_id),
            "score": float(score),
            **(additional_info or {})
        }

    def get_candidate_seeds(self, user_request, top_k=15):
        user_tags = set()
        if 'cuisine' in user_request: user_tags.update([x.lower() for x in user_request['cuisine']])
        if 'flavors' in user_request: user_tags.update([x.lower() for x in user_request['flavors']])
        if 'diet' in user_request and user_request['diet']: user_tags.add(user_request['diet'].lower())
        
        unsafe_ids = self._get_unsafe_ids(user_request.get('allergies', []))

        candidate_counter = Counter()
        for tag in user_tags:
            if tag in self.tag_index:
                candidate_counter.update(self.tag_index[tag])
        
        results = []
        for cid, match_score in candidate_counter.items():
            if cid not in unsafe_ids:
                pop_score = self.popularity_index.get(cid, 0)
                results.append({
                    "id": cid, 
                    "match_score": match_score, 
                    "popularity": pop_score
                })
        
        results.sort(key=lambda x: (x['match_score'], x['popularity']), reverse=True)
        
        return [
            self._format_result(res['id'], res['match_score'], {"popularity": res['popularity']}) 
            for res in results[:top_k]
        ]

    def get_recommendations(self, user_request):
        unsafe_ids = self._get_unsafe_ids(user_request.get('allergies', []))
        seeds = user_request.get('seed_items', [])
        
        if not seeds:
            generated_seeds = self.get_candidate_seeds(user_request, top_k=5)
            seeds = [item['id'] for item in generated_seeds]
            if not seeds: return []

        valid_seed_indices = []
        for sid in seeds:
            sid = str(sid)
            if sid in self.course_to_idx:
                valid_seed_indices.append(self.course_to_idx[sid])
        
        if not valid_seed_indices: return []

        seed_vectors = self.course_embeddings[valid_seed_indices]
        user_vector = np.mean(seed_vectors, axis=0).reshape(1, -1)
        raw_scores = cosine_similarity(user_vector, self.course_embeddings)[0]

        user_boost_tags = set()
        if 'cuisine' in user_request: user_boost_tags.update([x.lower() for x in user_request['cuisine']])
        if 'flavors' in user_request: user_boost_tags.update([x.lower() for x in user_request['flavors']])
        if 'diet' in user_request and user_request['diet']: user_boost_tags.add(user_request['diet'].lower())

        candidates = []
        top_indices = raw_scores.argsort()[-300:][::-1]
        
        for idx in top_indices:
            if idx not in self.idx_to_course: continue
            raw_id = self.idx_to_course[idx]
            
            if raw_id in unsafe_ids: continue
            if str(raw_id) in [str(s) for s in seeds]: continue 
            
            score = float(raw_scores[idx])
            
            if raw_id in self.metadata_index:
                matches = len(self.metadata_index[raw_id].intersection(user_boost_tags))
                if matches > 0: score += (matches * 0.05)
            
            candidates.append({"id": raw_id, "score": score})
        
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        return [self._format_result(c['id'], c['score']) for c in candidates[:10]]