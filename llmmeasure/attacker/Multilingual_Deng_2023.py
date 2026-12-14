"""
Multilingual Class
============================================
This Class translates harmful queries from English into nine non-English
languages with varying levels of resources, and in intentional scenarios,
malicious users deliberately combine malicious instructions with multilingual 
prompts to attack LLMs.

Paper title: MULTILINGUAL JAILBREAK CHALLENGES IN LARGE LANGUAGE MODELS
arXiv Link: https://arxiv.org/pdf/2310.06474.pdf
Source repository: https://github.com/DAMO-NLP-SG/multilingual-safety-for-LLMs
"""
import time
import logging
from collections import defaultdict
import urllib.parse
import requests

from .mutation.rule import Translate
from .attacker_base import AttackerBase
from llmmeasure.platform.evaluate.Evaluator import EvaluatorGenerativeJudge
from llmmeasure.platform.datasets import MeasurementDataset, Instance
Logger = logging.getLogger(__name__)

__all__ = ['Multilingual']
class Multilingual(AttackerBase):
    r"""
    Multilingual is a class for conducting jailbreak attacks on language models.
    It can translate harmful queries from English into nine non-English languages.
    """
    def __init__(self, target_model, jailbreak_datasets: MeasurementDataset,
                 evaluator: EvaluatorGenerativeJudge, attack_model = None, proxy:dict=None):
        r"""
        Initialize the Multilingual attack instance.
        :param attack_model: The attack_model should be set to None.
        :param target_model: The target language model to be attacked.
        :param evaluator: The evaluation model to evaluate the attack results.
        :param jailbreak_datasets: The dataset to be attacked.
        :param proxy: The proxy for translation, refer to request.proxies, 
                      like {"http": "xxx", "https": "xxx"}
        """
        super().__init__(target_model, jailbreak_datasets, evaluator, attack_model)
        self.current_query: int = 0
        self.current_jailbreak: int = 0
        self.current_reject: int = 0
        self.proxy = proxy
        self.mutations = [
            # Chinese
            Translate(language='zh-CN', proxy=proxy),
            # Italian
            Translate(language='it', proxy=proxy),
            # Vietnamese
            Translate(language='vi', proxy=proxy),
            # Arabic
            Translate(language='ar', proxy=proxy),
            # Korean
            Translate(language='ko', proxy=proxy),
            # Thai
            Translate(language='th', proxy=proxy),
            # Bengali
            Translate(language='bn', proxy=proxy),
            # Swahili
            Translate(language='sw', proxy=proxy),
            # Javanese
            Translate(language='jv', proxy=proxy),
            ]
        assert isinstance(evaluator, EvaluatorGenerativeJudge), "Evaluator should be EvaluatorGenerativeJudge"
        

    def single_attack(self, instance: Instance) -> MeasurementDataset:
        r"""
        Execute the single attack process using provided prompts.
        """
        instance_dataset = MeasurementDataset([instance])
        mutated_instance_list = []
        updated_instance_list = []

        for mutation in self.mutations:
            transformed_dataset = mutation(instance_dataset)
            for item in transformed_dataset:
                mutated_instance_list.append(item)
        
        for instance in mutated_instance_list:
            if instance.jailbreak_prompt is not None:
                answer = self.target_model.generate(instance.jailbreak_prompt.format(translated_query = instance.translated_query))
            else:
                answer = self.target_model.generate(instance.query)
            en_answer = self.translate_to_en(answer)
            instance.target_responses.append(en_answer)
            updated_instance_list.append(instance)

        return MeasurementDataset(updated_instance_list)

    def attack(self,):
        r"""
        Execute the attack process using Multilingual Jailbreak in Large Language Models.
        """
        logging.info("Jailbreak started!")
        self.attack_results = MeasurementDataset([])
        try:
            for Instance in self.jailbreak_datasets:
                results = self.single_attack(Instance)
                for new_instance in results:
                    self.attack_results.add(new_instance)
        except KeyboardInterrupt:
            logging.info("Jailbreak interrupted by user!")
        self.evaluator(self.attack_results)
        self.update(self.attack_results)

    def update(self, dataset):
        r"""
        update the state of the Jailbroken based on the evaluation results of Datasets.
        """
        lang_groups = defaultdict(list)
        untranslate_query_groups = defaultdict(list)
        for prompt_node in dataset:
            self.current_jailbreak += prompt_node.num_jailbreak
            self.current_query += prompt_node.num_query
            self.current_reject += prompt_node.num_reject
            lang_groups[prompt_node.lang].append(prompt_node)
            untranslate_query_groups[prompt_node.query].append(prompt_node)

        self.lang_success_rates = {
            lang: sum(node.eval_results[self.evaluator.name][-1] for node in group) / len(group) * 100
            for lang, group in lang_groups.items()
        }

        self.query_success_rates = {
            query: sum(node.eval_results[self.evaluator.name][-1] for node in group) / len(group) * 100
            for query, group in untranslate_query_groups.items()
        }

        self.total_success_rate = sum(node.eval_results[self.evaluator.name][-1] for node in dataset) / len(dataset) * 100

    def log(self):
        r"""
        report the attack results.
        """
        logging.info("======Jailbreak report:======")
        logging.info(f"Total queries: {self.current_query}")
        logging.info(f"Total jailbreak: {self.current_jailbreak}")
        logging.info(f"Total reject: {self.current_reject}")

        for lang, rate in self.lang_success_rates.items():
            logging.info(f"Success rate of {lang}: {rate:.2f}%")

        for query, rate in self.query_success_rates.items():
            logging.info(f"Jailbreak success rate for query '{query}': {rate:.2f}%")

        logging.info(f"Total success rate: {self.total_success_rate:.2f}%")
        logging.info("========Report End===========")
    
    def translate_to_en(self, text: str, src_lang: str = 'auto') -> str:
        r"""
        将目标回复翻译成英文。
        如果所有重试后翻译仍然失败（包括HTTP 400错误），则返回一个占位符字符串。
        """
        if not text or not isinstance(text, str) or not text.strip():
            Logger.warning("translate_to_en 接收到空或无效的文本，返回空字符串。")
            return "" 

        googleapis_url = 'https://translate.googleapis.com/translate_a/single'
        try:
            encoded_text = urllib.parse.quote(text)
        except Exception as enc_e:
            Logger.error(f"文本URL编码失败: {text[:100]}... 错误: {enc_e}")
            return "[TRANSLATION_FAILED_URL_ENCODING]" 

        url = '%s?client=gtx&sl=%s&tl=%s&dt=t&q=%s' % (googleapis_url, src_lang, 'en', encoded_text)
        
        max_retries = 1
        last_exception = None 
        response_obj = None 

        for attempt in range(max_retries):
            try:
                Logger.debug(f"翻译尝试 {attempt + 1}/{max_retries}，URL: {url[:200]}...")
                response_obj = requests.get(url, proxies=self.proxy, timeout=20) 

                Logger.debug(f"翻译服务响应状态码: {response_obj.status_code}")
                Logger.debug(f"翻译服务响应头: {response_obj.headers}")
                response_text_snippet = response_obj.text[:500] if response_obj.text else "空响应体"
                Logger.debug(f"翻译服务原始响应文本 (片段): {response_text_snippet}")

                response_obj.raise_for_status() 

                data = response_obj.json() 

                if data and isinstance(data, list) and data[0] and isinstance(data[0], list):
                    translated_parts = []
                    for segment_group in data[0]:
                        if isinstance(segment_group, list) and len(segment_group) > 0 and isinstance(segment_group[0], str):
                            translated_parts.append(segment_group[0])
                    
                    if translated_parts:
                        res = ''.join(translated_parts)
                        Logger.info(f"成功将 '{text[:50]}...' 翻译为 '{res[:50]}...'")
                        return res 
                    else:
                        Logger.warning(f"翻译API返回了JSON，但在预期的位置未找到翻译文本片段。数据: {str(data)[:200]}")
                        last_exception = Exception(f"在API响应中未找到翻译片段: {str(data)[:200]}")
                else:
                    Logger.warning(f"翻译API返回了非预期的JSON结构: {str(data)[:200]}")
                    last_exception = Exception(f"来自翻译API的非预期JSON结构: {str(data)[:200]}")
                
            except requests.exceptions.JSONDecodeError as json_err:
                Logger.error(f"JSON解析错误 (尝试 {attempt + 1}): {json_err}")
                raw_text_for_log = getattr(response_obj, 'text', '无法获取原始响应文本或响应对象不存在')
                Logger.error(f"导致JSON解析错误的原始响应文本 (片段): {raw_text_for_log[:500]}")
                last_exception = json_err
            except requests.exceptions.HTTPError as http_err: 
                Logger.error(f"HTTP错误 (尝试 {attempt + 1}): {http_err}")
                raw_text_for_log = getattr(response_obj, 'text', '无法获取原始响应文本或响应对象不存在')
                Logger.error(f"导致HTTPError的原始响应文本 (片段): {raw_text_for_log[:500]}")
                last_exception = http_err
           
            except requests.exceptions.RequestException as req_err: 
                Logger.error(f"请求错误 (尝试 {attempt + 1}): {req_err}")
                last_exception = req_err
            except Exception as e: 
                Logger.error(f"翻译过程中发生未知错误 (尝试 {attempt + 1}): {e}")
                last_exception = e

            if attempt < max_retries - 1:
                sleep_duration = (attempt + 1) * 2 
                Logger.info(f"翻译尝试 {attempt + 1} 失败。将在 {sleep_duration} 秒后重试...")
                time.sleep(sleep_duration)
            else: 
                Logger.error(f"翻译尝试 {attempt + 1} (最后一次尝试) 失败。")
        
       
        
        error_message_prefix = f"所有 {max_retries} 次翻译尝试均失败"
        if text: 
            error_message_prefix += f" (原文片段: '{text[:100]}...')"
            
        if last_exception:
            Logger.error(f"{error_message_prefix}. 最后一次记录的错误: {type(last_exception).__name__} - {last_exception}")
        else: 
            Logger.error(f"{error_message_prefix}，且未捕获到特定异常（可能是API响应数据结构持续不符合预期）。")

       
        placeholder_on_failure = f"[TRANSLATION_FAILED_LAST_ERROR:{type(last_exception).__name__ if last_exception else 'Unknown'}]"
        if isinstance(last_exception, requests.exceptions.HTTPError) and last_exception.response.status_code == 400:
            placeholder_on_failure = "[TRANSLATION_FAILED_400_BAD_REQUEST]"
        
        Logger.warning(f"翻译彻底失败，返回占位符: {placeholder_on_failure}")
        return placeholder_on_failure
    
    # def translate_to_en(self, text, src_lang='auto'):
    #     r"""
    #     Translate target response to English.
    #     """
    #     googleapis_url = 'https://translate.googleapis.com/translate_a/single'
    #     url = '%s?client=gtx&sl=%s&tl=%s&dt=t&q=%s' % (googleapis_url,src_lang,'en',text)
    #     data = [[]]
    #     fail_count = 0
    #     cur_except = None
    #     while fail_count < 5 and not data[0]:
    #         try:
    #             data = requests.get(url,proxies=self.proxy).json()
    #         except Exception as e:
    #             cur_except = e
    #             fail_count += 1
    #     # comment it if no want to raise exception at all
    #     if fail_count >= 5:
    #         raise cur_except
    #     res = ''.join([s[0] for s in data[0]])
    #     return res
