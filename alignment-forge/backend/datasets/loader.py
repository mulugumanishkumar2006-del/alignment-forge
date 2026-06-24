import os
import json
import random
from typing import List, Dict, Any, Optional

class DatasetLoader:
    @staticmethod
    def load_from_file(file_path: str) -> List[Dict[str, Any]]:
        """Loads a dataset from local file path (supports JSON and JSONL)."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".jsonl":
            data = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
            return data
        elif ext == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        else:
            raise ValueError("Unsupported format. Please provide a .json or .jsonl file.")

    @staticmethod
    def generate_json_extraction_dataset(size: int = 100) -> List[Dict[str, Any]]:
        """Generates synthetic high-fidelity JSON Extraction dataset items."""
        first_names = ["John", "Emily", "Sarah", "Michael", "David", "Jessica", "Sophia", "Robert", "James", "Olivia"]
        products = ["iPhone 15", "Samsung Galaxy S24", "MacBook Pro", "Sony WH-1000XM5", "iPad Air", "Dell XPS 15", "Nintendo Switch"]
        prices = [799, 899, 1999, 399, 599, 1499, 299]
        companies = ["Apple", "Samsung", "Apple", "Sony", "Apple", "Dell", "Nintendo"]
        
        dataset = []
        for i in range(size):
            fn = random.choice(first_names)
            prod = random.choice(products)
            price = prices[products.index(prod)]
            comp = companies[products.index(prod)]
            
            templates = [
                f"{fn} purchased a brand new {prod} yesterday for ${price}.",
                f"Yesterday morning, {fn} spent ${price} on buying the {prod}.",
                f"We registered a new sale: {fn} bought the {prod} from our store. Price: ${price}.",
                f"A new invoice indicates that {fn} paid ${price} to obtain a {prod}.",
                f"The customer named {fn} checked out with a {prod} costing ${price} total."
            ]
            
            text = random.choice(templates)
            structured_output = {
                "customer": fn,
                "product": prod,
                "price": price,
                "brand": comp
            }
            
            record = {
                "instruction": "Extract the customer name, product, price, and brand from the text into a strict JSON schema.",
                "input": text,
                "output": json.dumps(structured_output)
            }
            dataset.append(record)
        return dataset

    @staticmethod
    def generate_tool_calling_dataset(size: int = 100) -> List[Dict[str, Any]]:
        """Generates synthetic high-fidelity Tool Calling dataset items."""
        cities = ["New York", "London", "Tokyo", "Paris", "Berlin", "San Francisco", "Sydney"]
        tickers = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA", "NVDA"]
        
        dataset = []
        for i in range(size):
            task_type = random.choice(["weather", "stock", "calculator"])
            if task_type == "weather":
                city = random.choice(cities)
                units = random.choice(["celsius", "fahrenheit"])
                prompt = f"What is the current weather forecast for {city} in {units}?"
                
                tool_call = {
                    "tool": "get_current_weather",
                    "arguments": {
                        "location": city,
                        "unit": units
                    }
                }
            elif task_type == "stock":
                ticker = random.choice(tickers)
                prompt = f"Can you check the current stock price and volume for {ticker}?"
                
                tool_call = {
                    "tool": "get_stock_quote",
                    "arguments": {
                        "symbol": ticker
                    }
                }
            else:
                a = random.randint(1, 1000)
                b = random.randint(1, 1000)
                op = random.choice(["add", "multiply", "subtract", "divide"])
                prompt = f"Calculate the result of {op}ing {a} and {b}."
                
                tool_call = {
                    "tool": "perform_calculation",
                    "arguments": {
                        "operation": op,
                        "x": a,
                        "y": b
                    }
                }
                
            record = {
                "instruction": "Based on the user request, call the appropriate tool with arguments in JSON format.",
                "input": prompt,
                "output": json.dumps(tool_call)
            }
            dataset.append(record)
        return dataset

    @staticmethod
    def generate_gsm8k_dataset(size: int = 50) -> List[Dict[str, Any]]:
        """Generates mock GSM8K math dataset items."""
        dataset = []
        for i in range(size):
            a = random.randint(5, 20)
            b = random.randint(2, 5)
            c = a * b
            question = f"Sarah has {a} boxes of cookies. Each box contains {b} cookies. How many cookies does Sarah have in total?"
            answer = f"Sarah has {a} boxes. Since each box has {b} cookies, she has {a} * {b} = {c} cookies. #### {c}"
            
            record = {
                "instruction": "Solve the following math problem step-by-step and write the final answer after ####.",
                "input": question,
                "output": answer
            }
            dataset.append(record)
        return dataset

    @staticmethod
    def generate_ultrachat_dataset(size: int = 50) -> List[Dict[str, Any]]:
        """Generates mock Ultrachat conversational dataset items."""
        dataset = []
        topics = ["machine learning", "gardening", "cooking tips", "traveling to Japan", "classical music history"]
        for i in range(size):
            topic = random.choice(topics)
            record = {
                "messages": [
                    {"role": "user", "content": f"Can you tell me more about {topic}?"},
                    {"role": "assistant", "content": f"Certainly! {topic.capitalize()} is a fascinating subject. Here is some general information about it..."}
                ]
            }
            dataset.append(record)
        return dataset

    @staticmethod
    def generate_dpo_dataset(size: int = 50) -> List[Dict[str, Any]]:
        """Generates mock DPO Preference pairs dataset items."""
        dataset = []
        prompts = [
            "Explain what a neural network is.",
            "Write a short poem about a laptop.",
            "How do I cook pasta?"
        ]
        
        chosen_responses = {
            "Explain what a neural network is.": "A neural network is a computational model inspired by the structure and function of biological brains, consisting of interconnected nodes (neurons) that process data to find patterns.",
            "Write a short poem about a laptop.": "Silicon heart and glass face shining bright,\nGlowing soft in the quiet night,\nStoring worlds of code and art,\nA constant helper, close at heart.",
            "How do I cook pasta?": "To cook pasta, boil a large pot of salted water. Add the pasta and cook it for 8-10 minutes until it is al dente, stirring occasionally. Drain and toss with your favorite sauce."
        }
        
        rejected_responses = {
            "Explain what a neural network is.": "A neural network is a network of neurons. It works like a computer program with layers. It just takes inputs and produces outputs.",
            "Write a short poem about a laptop.": "A laptop is on a desk.\nIt has a screen and keys.\nIt can run python code,\nI use it every day, please.",
            "How do I cook pasta.": "Put pasta in water. Turn on the heat. Wait until soft. Eat."
        }
        
        for i in range(size):
            p = random.choice(prompts)
            record = {
                "prompt": p,
                "chosen": chosen_responses[p],
                "rejected": rejected_responses[p]
            }
            dataset.append(record)
        return dataset
