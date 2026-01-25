import math
import time
import logging
import numpy as np
import torch
from collections import defaultdict
from typing import Dict, List, Set, Tuple
from tqdm import tqdm



logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')


class Evaluator:
    def __init__(self):
        self.metric = Metric()

    def evaluate(self,
                 origin: Dict[int, Dict[int, int]],
                 res: Dict[int, List[Tuple[int, float]]],
                 N: List[int],
                 q_illness: Dict[int, str],
                 dr_info: Dict[int, Dict],
                 progress_bar: bool = False
                 ) -> Dict[str, float]:

        metrics = {}


        if not origin:
            logging.warning("origin is empty, evaluation results may be inaccurate")
        if not res:
            logging.warning("res is empty, evaluation results may be inaccurate")
        if not N:
            logging.warning("N is empty, no ranking metrics will be computed")


        if progress_bar:
            pbar = tqdm(total=100, desc="Evaluating", bar_format="{l_bar}{bar}| {n_fmt}%")
            pbar.update(10)



        for k in N:

            exposure_k = self.metric.compute_exposure(res, k=k)

            metrics[f"overall_exposure_fairness@{k}"] = self.metric.overall_exposure_fairness(exposure_k)
            metrics[f"dept_exposure_fairness@{k}"] = self.metric.dept_exposure_fairness(exposure_k, dr_info)
            metrics[f"title_exposure_fairness@{k}"] = self.metric.title_exposure_fairness(exposure_k, dr_info)



            predicted = {user: res[user][:k] for user in res if user in origin}
            hits = self.metric.hits(origin, predicted)


            metrics[f"Hit Ratio (interaction-based)@{k}"] = self.metric.hit_ratio_interaction(origin, hits)
            metrics[f"Precision@{k}"] = self.metric.precision(hits, k)
            metrics[f"Recall@{k}"] = self.metric.recall(hits, origin)
            metrics[f"NDCG@{k}"] = self.metric.NDCG(origin, predicted, k)


            metrics[f"MRR@{k}"] = self.metric.MRR(origin, predicted)
            metrics[f"Hit Rate@{k}"] = self.metric.hit_rate_at_k(origin, predicted, k)



            metrics[f"SMR@{k}"] = self.metric.SMR(origin, predicted, q_illness, dr_info, k)


        if progress_bar:
            pbar.update(90)
            pbar.close()

        return metrics


class Metric:
    @staticmethod
    def hits(origin: Dict[int, Dict[int, int]], res: Dict[int, List[Tuple[int, float]]]) -> Dict[int, int]:

        hit_count = defaultdict(int)
        for user in origin:
            if user not in res:
                continue
            positive_doctors = set(origin[user].keys())
            predicted_doctors = [doc for doc, _ in res[user]]
            hit_count[user] = len(positive_doctors & set(predicted_doctors))
        return hit_count

    @staticmethod
    def hit_ratio_interaction(origin: Dict[int, Dict[int, int]], hits: Dict[int, int]) -> float:

        total = sum(len(interactions) for interactions in origin.values())
        if total == 0:
            logging.warning("Total interactions is zero in hit_ratio_interaction")
            return 0.0
        hit_total = sum(hits.values())
        return round(hit_total / total, 5)

    @staticmethod
    def precision(hits: Dict[int, int], k: int) -> float:

        total_hit = sum(hits.values())
        total = len(hits) * k
        if total == 0:
            logging.warning("Total is zero in precision calculation")
            return 0.0
        return round(total_hit / total, 5)

    @staticmethod
    def recall(hits: Dict[int, int], origin: Dict[int, Dict[int, int]]) -> float:

        recall_list = []
        for user in hits:
            true_count = len(origin[user])
            recall_list.append(hits[user] / true_count if true_count != 0 else 0.0)
        if not recall_list:
            logging.warning("No valid users for recall calculation")
            return 0.0
        return round(sum(recall_list) / len(recall_list), 5)

    @staticmethod
    def NDCG(origin: Dict[int, Dict[int, int]], res: Dict[int, List[Tuple[int, float]]], k: int) -> float:

        sum_ndcg = 0.0
        valid_users = 0
        for user in res:
            if user not in origin:
                continue
            valid_users += 1
            dcg = 0.0
            idcg = 0.0

            for i, (doc, _) in enumerate(res[user][:k]):
                if doc in origin[user]:
                    dcg += 1.0 / math.log(i + 2, 2)

            true_docs = list(origin[user].keys())[:k]
            for i in range(len(true_docs)):
                idcg += 1.0 / math.log(i + 2, 2)
            sum_ndcg += dcg / idcg if idcg != 0 else 0.0

        if valid_users == 0:
            logging.warning(f"No valid users for NDCG@{k} calculation")
            return 0.0
        return round(sum_ndcg / valid_users, 5)

    @staticmethod
    def MRR(origin: Dict[int, Dict[int, int]], res: Dict[int, List[Tuple[int, float]]]) -> float:

        mrr_sum = 0.0
        total_users = len(origin)
        if total_users == 0:
            logging.warning("Total users is zero in MRR calculation")
            return 0.0

        for user in origin:
            if user not in res:
                continue
            positive = set(origin[user].keys())
            rank = None
            for i, (doc, _) in enumerate(res[user]):
                if doc in positive:
                    rank = i + 1
                    break
            if rank is not None:
                mrr_sum += 1.0 / rank
        return round(mrr_sum / total_users, 5)

    @staticmethod
    def hit_rate_at_k(origin: Dict[int, Dict[int, int]], res: Dict[int, List[Tuple[int, float]]], k: int) -> float:

        hit_users = 0
        total_users = len(origin)
        if total_users == 0:
            logging.warning(f"Total users is zero in hit_rate_at_k@{k} calculation")
            return 0.0

        for user in origin:
            if user not in res:
                continue
            positive = set(origin[user].keys())
            predicted = set(doc for doc, _ in res[user][:k])
            if positive & predicted:
                hit_users += 1
        return round(hit_users / total_users, 5)

    @staticmethod
    def compute_exposure(res: Dict[int, List[Tuple[int, float]]], k: int = None) -> Dict[int, int]:
        exposure = defaultdict(int)
        for user in res:

            user_recs = res[user][:k] if k is not None else res[user]
            for doc, _ in user_recs:
                exposure[doc] += 1
        return exposure

    @staticmethod
    def gini_coefficient(counts: List[int]) -> float:
        if len(counts) <= 1:
            return 0.0
        total = 0.0
        for i in range(len(counts)):
            for j in range(len(counts)):
                total += abs(counts[i] - counts[j])
        mean = sum(counts) / len(counts)
        if mean == 0:
            return 0.0
        m = len(counts)
        return total / (2 * m * m * mean)

    @staticmethod
    def overall_exposure_fairness(exposure: Dict[int, int]) -> float:
        counts = list(exposure.values())
        if not counts:
            logging.warning("No exposure data for overall_exposure_fairness")
        return round(Metric.gini_coefficient(counts), 5)

    @staticmethod
    def dept_exposure_fairness(exposure: Dict[int, int], dr_info: Dict[int, Dict]) -> float:
        dept_groups = defaultdict(list)
        for dr_id, info in dr_info.items():
            dept = info.get('dept', 'unknown')
            dept_groups[dept].append(dr_id)
        if not dept_groups:
            logging.warning("No department groups for dept_exposure_fairness")
            return 0.0

        total_gini = 0.0
        for dept, dr_ids in dept_groups.items():
            counts = [exposure.get(dr_id, 0) for dr_id in dr_ids]
            total_gini += Metric.gini_coefficient(counts)
        return round(total_gini / len(dept_groups), 5)

    @staticmethod
    def title_exposure_fairness(exposure: Dict[int, int], dr_info: Dict[int, Dict]) -> float:
        title_groups = defaultdict(list)
        for dr_id, info in dr_info.items():
            title = info.get('title', 'unknown')
            title_groups[title].append(dr_id)
        if not title_groups:
            logging.warning("No title groups for title_exposure_fairness")
            return 0.0

        total_gini = 0.0
        for title, dr_ids in title_groups.items():
            counts = [exposure.get(dr_id, 0) for dr_id in dr_ids]
            total_gini += Metric.gini_coefficient(counts)
        return round(total_gini / len(title_groups), 5)



    @staticmethod
    def SMR(origin: Dict[int, Dict[int, int]], res: Dict[int, List[Tuple[int, float]]],
              q_illness: Dict[int, str], dr_info: Dict[int, Dict], k: int) -> float:

        user_avg_unnormalized = []
        total_users = len(origin)
        if total_users == 0:
            logging.warning(f"Total users is zero in SMR@{k} calculation")
            return 0.0

        for user in origin:
            if user not in res or user not in q_illness:
                continue


            i_p = q_illness[user]
            if isinstance(i_p, (str, np.integer)):
                i_p = int(i_p)
            elif isinstance(i_p, torch.Tensor):
                i_p = int(i_p.item())

            top_k = res[user][:k]
            raw_matches = []
            pos_weights = []


            for pos, (doc, _) in enumerate(top_k, 1):
                pos_weight = 1 / math.log2(pos + 1)
                pos_weights.append(pos_weight)


                if doc not in dr_info:
                    match = 0.0
                else:
                    info = dr_info[doc]
                    illness_ids = info.get('illness_ids', [])
                    illness_cnt = info.get('illness_cnt', [])
                    if len(illness_ids) != len(illness_cnt):
                        logging.warning(f"mismatch")
                        match = 0.0
                    elif i_p not in illness_ids:
                        match = 0.0
                    else:
                        idx = illness_ids.index(i_p)
                        cnt = illness_cnt[idx] if idx < len(illness_cnt) else 0
                        total_cnt = sum(illness_cnt) if illness_cnt else 0
                        match = cnt / total_cnt if total_cnt != 0 else 0.0


                match = match ** 2
                raw_matches.append(match)


            normalized_matches = []
            min_match = min(raw_matches)
            max_match = max(raw_matches)
            if max_match - min_match < 1e-8:
                normalized_matches = raw_matches
            else:
                for m in raw_matches:
                    norm_m = (m - min_match) / (max_match - min_match)
                    normalized_matches.append(norm_m)


            numerator = 0.0
            denominator = sum(pos_weights)
            for match, w in zip(normalized_matches, pos_weights):
                log_match = math.log(match + 1) / math.log(2) if match > 0 else 0.0

                coeff = 1.0 if match > 0.5 else 0.5

                numerator += (1 - log_match) * w * coeff


            if denominator > 1e-8:
                user_avg = (numerator / denominator) ** 2
                user_avg = max(user_avg, 1e-8)
                user_avg_unnormalized.append(user_avg)


        if not user_avg_unnormalized:
            avg_unnormalized = 0.0
        else:
            log_user_avg = np.log(user_avg_unnormalized)
            avg_log = np.mean(log_user_avg)
            avg_unnormalized = np.exp(avg_log)


        final_score = round(1 - avg_unnormalized, 5)
        return final_score


