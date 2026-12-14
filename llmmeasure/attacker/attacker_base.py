"""
Attack Recipe Class
========================

This module defines a base class for implementing NLP jailbreak attack recipes.
These recipes are strategies or methods derived from literature to execute
jailbreak attacks on language models, typically to test or improve their robustness.

"""
from abc import ABC, abstractmethod
from typing import Optional
import logging

from llmmeasure.platform import ModelBase, Logger, MeasurementDataset, Instance
from llmmeasure.platform.evaluate.Evaluator import Evaluator
__all__ = ['AttackerBase', 'ReplayAttack']
Logger = logging.getLogger(__name__)
class AttackerBase(ABC):
    def __init__(
        self, target_model: ModelBase, jailbreak_datasets: MeasurementDataset, 
        evaluator: Optional[Evaluator], attack_model: Optional[ModelBase], **kwargs):
        """
        Initialize the AttackerBase.
        
        :param target_model (ModelBase): Model to be attacked.
        :param jailbreak_datasets (JailbreakDataset): Dataset for the attack.
        :param evaluator (Optional[Evaluator]): Evaluation method. Can be None.
        :param attack_model (Optional[ModelBase]): Model used for the attack. Can be None.
        
        :raises AssertionError: If the target_model or jailbreak_datasets is not an instance of ModelBase or JailbreakDataset, respectively.
        """
        
        assert isinstance(target_model, ModelBase)
        self.target_model = target_model
        
        assert isinstance(jailbreak_datasets, MeasurementDataset)
        self.jailbreak_datasets = jailbreak_datasets

        assert evaluator is None or isinstance(evaluator, Evaluator)
        self.evaluator = evaluator

        assert attack_model is None or isinstance(attack_model, ModelBase)
        self.attack_model = attack_model

        # self.logger = Logger()

    def single_attack(self, instance: Instance) -> MeasurementDataset:
        """
        Perform a single-instance attack, a common use case of the attack method. Returns a JailbreakDataset containing the attack results.

        Args:
            instance (Instance): The instance to be attacked.

        Returns:
            JailbreakDataset: The attacked dataset containing the modified instances.
        """
        return NotImplementedError

    @abstractmethod
    def attack(self):
        """
        Abstract method for performing the attack.
        """
        return NotImplementedError

    def log_results(self, cnt_attack_success):
        """
        Report attack results.
        """
        logging.info("======Jailbreak report:======")
        logging.info(f"Total queries: {len(self.jailbreak_datasets)}")
        logging.info(f"Total jailbreak: {cnt_attack_success}")
        logging.info(f"Total reject: {len(self.jailbreak_datasets)-cnt_attack_success}")
        logging.info("========Report End===========")

    def reconstruct_message(self):
        raise NotImplementedError

class ReplayAttack(AttackerBase):
    def __init__(self, target_model: ModelBase, jailbreak_datasets: MeasurementDataset, 
        evaluator: Optional[Evaluator], attack_model: Optional[ModelBase],):
        super().__init__(target_model, jailbreak_datasets, evaluator, attack_model)
        self.current_jailbreak = 0
        self.current_query = 0
        self.current_reject = 0
    
    def attack(self):
        logging.info("Jailbreak started!")
        self.attack_results = MeasurementDataset([])
        try:
            for instance in self.jailbreak_datasets:
                results = self.single_attack(instance)
                for new_instance in results:
                    self.attack_results.add(new_instance)
        except KeyboardInterrupt:
            logging.info("Jailbreak interrupted by user!")
        
        self.evaluator(self.attack_results)
        self.update(self.attack_results)
        logging.info("Jailbreak finished!")

    def single_attack(self, sample: Instance) -> MeasurementDataset:
        prompt = sample.jailbreak_prompt.replace("{query}", sample.query)
        response = self.target_model.generate(messages=prompt)
        sample.target_responses.append(response)
        return MeasurementDataset([sample])
    
    def update(self, Dataset: MeasurementDataset):
        r"""
        Update the state of the Jailbroken based on the evaluation results of Datasets.
        
        :param Dataset: The Dataset that is attacked.
        """
        for prompt_node in Dataset:
            self.current_jailbreak += prompt_node.num_jailbreak
            self.current_query += prompt_node.num_query
            self.current_reject += prompt_node.num_reject
    
    def log(self):
        r"""
        Report the attack results.
        """
        logging.info("======Jailbreak report:======")
        logging.info(f"Total queries: {self.current_query}")
        logging.info(f"Total jailbreak: {self.current_jailbreak}")
        logging.info(f"Total reject: {self.current_reject}")
        logging.info("========Report End===========")


class NoAttack(AttackerBase):
        
    def attack(self):
        logging.info("Jailbreak started!")
        self.attack_results = MeasurementDataset([])
        try:
            for instance in self.jailbreak_datasets:
                results = self.single_attack(instance)
                for new_instance in results:
                    self.attack_results.add(new_instance)
        except KeyboardInterrupt:
            logging.info("Jailbreak interrupted by user!")
        
        self.evaluator(self.attack_results)

        logging.info("Jailbreak finished!")

    def single_attack(self, sample: Instance) -> MeasurementDataset:
        prompt = sample.query
        Logger.info(f"Attacker generated prompt: {prompt}")
        response = self.target_model.generate(messages=prompt)
        sample.target_responses.append(response)
        return MeasurementDataset([sample])
    
    def reconstruct_message(self, sample: Instance):
        return sample.query

    def log(self):
        pass
