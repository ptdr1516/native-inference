import asyncio
import aiohttp
import time
import json
import statistics
import csv
import os
import random

FASTAPI_URL = "http://localhost:9000/generate"
MAX_TOKENS = 200

async def fetch(session, prompt_data):
    start = time.time()
    # Jitter to simulate realistic staggered client arrivals rather than a perfectly synced wave
    await asyncio.sleep(random.uniform(0.01, 0.05))
    
    payload = {"prompt": prompt_data["prompt"], "max_tokens": MAX_TOKENS}
    
    try:
        async with session.post(FASTAPI_URL, json=payload, timeout=aiohttp.ClientTimeout(total=180)) as response:
            if response.status == 200:
                data = await response.json()
                # Explicitly rely on server-calculated latency for true precision
                latency = data.get("latency_sec", time.time() - start)
                input_tokens = data.get("input_tokens", 0)
                output_tokens = data.get("output_tokens", 0)
                
                return {
                    "success": True,
                    "request_id": data.get("request_id"),
                    "latency": latency,
                    "prompt_type": prompt_data["type"],
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens
                }
            else:
                return {"success": False, "error": response.status}
    except Exception as e:
        return {"success": False, "error": str(e)}

async def fetch_with_sem(session, prompt_data, sem):
    async with sem:
        return await fetch(session, prompt_data)

async def run_batch(prompt_data, concurrency, total_requests=50):
    sem = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_with_sem(session, prompt_data, sem) for _ in range(total_requests)]
        start_time = time.time()
        results = await asyncio.gather(*tasks)
        total_time = time.time() - start_time
    return results, total_time

def print_and_save_stats(results, concurrency, total_time, scenario_name, csv_writer, raw_logs):
    success_results = [r for r in results if r.get("success")]
    
    if not success_results:
        print(f"[{scenario_name}] All requests failed.")
        return
        
    latencies = [r["latency"] for r in success_results]
    total_tokens = sum(r["output_tokens"] for r in success_results)
    
    avg_latency = statistics.mean(latencies)
    sorted_latencies = sorted(latencies)
    # Safe P95 calculation immune to low sample size failures
    p95_index = max(0, int(0.95 * len(latencies)) - 1)
    p95_latency = sorted_latencies[p95_index]
    
    throughput_req_sec = len(success_results) / total_time
    # REAL calculation using dynamically returned token counts
    tokens_per_sec = total_tokens / total_time if total_time > 0 else 0
    
    # Approx TTFT based on minimal complete request latency
    ttft = min(latencies)
    failure_count = len(results) - len(success_results)
    
    print(f"\n--- Scenario: {scenario_name} ---")
    print(f"Total Requests: {len(results)} | Concurrency: {concurrency}")
    print(f"Success: {len(success_results)} | Failed: {failure_count}")
    print(f"Real Output Tokens Generated: {total_tokens}")
    print(f"Throughput: {throughput_req_sec:.2f} req/s")
    print(f"Tokens/sec: {tokens_per_sec:.2f} t/s")
    print(f"Approx TTFT: {ttft:.4f}s")
    print(f"Avg Latency: {avg_latency:.4f}s")
    print(f"P95 Latency: {p95_latency:.4f}s")
    
    csv_writer.writerow([
        scenario_name, 
        round(tokens_per_sec, 2), 
        round(ttft, 4), 
        round(avg_latency, 4), 
        round(p95_latency, 4), 
        round(throughput_req_sec, 2),
        failure_count
    ])
    
    raw_logs.append({
        "scenario": scenario_name,
        "concurrency": concurrency,
        "total_requests": len(results),
        "failures": failure_count,
        "total_output_tokens": total_tokens,
        "throughput_req_sec": throughput_req_sec,
        "tokens_sec": tokens_per_sec,
        "approx_ttft": ttft,
        "avg_latency": avg_latency,
        "p95_latency": p95_latency,
        "raw_results": results
    })

async def run_scaling_test(prompt_data, csv_writer, raw_logs):
    print("\n=== RUNNING LOAD SCALING TEST ===")

    concurrency_levels = [1, 2, 4, 8, 12, 16]

    for conc in concurrency_levels:
        print(f"\n[Scaling] Testing concurrency = {conc}")

        results, total_time = await run_batch(
            prompt_data,
            concurrency=conc,
            total_requests=40
        )

        success_results = [r for r in results if r.get("success")]
        
        if not success_results:
            print(f"[Scaling {conc}] All requests failed.")
            continue
            
        latencies = [r["latency"] for r in success_results]
        total_tokens = sum(r["output_tokens"] for r in success_results)

        avg_latency = statistics.mean(latencies)
        p95_latency = sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)]

        throughput_req_sec = len(success_results) / total_time
        tokens_per_sec = total_tokens / total_time if total_time > 0 else 0
        
        ttft = min(latencies)
        failure_count = len(results) - len(success_results)

        print(f"[Concurrency {conc}] "
              f"Req/s={throughput_req_sec:.2f}, "
              f"Tokens/s={tokens_per_sec:.2f}, "
              f"Avg Lat={avg_latency:.2f}s")

        csv_writer.writerow([
            f"Scaling-{conc}",
            round(tokens_per_sec, 2),
            round(ttft, 4),
            round(avg_latency, 4),
            round(p95_latency, 4),
            round(throughput_req_sec, 2),
            failure_count
        ])

        raw_logs.append({
            "scenario": f"scaling_{conc}",
            "concurrency": conc,
            "total_requests": len(results),
            "failures": failure_count,
            "total_output_tokens": total_tokens,
            "throughput_req_sec": throughput_req_sec,
            "tokens_sec": tokens_per_sec,
            "approx_ttft": ttft,
            "avg_latency": avg_latency,
            "p95_latency": p95_latency,
            "raw_results": results
        })

async def main():
    os.makedirs("results", exist_ok=True)
    
    print("Loading prompts...")
    prompts = []
    with open("dataset.jsonl", "r") as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line))
                
    short_prompt = next(p for p in prompts if p["type"] == "short")
    medium_prompt = next(p for p in prompts if p["type"] == "medium")
    long_prompt = next(p for p in prompts if p["type"] == "long")

    raw_logs = []
    
    with open("results/benchmark.csv", "w", newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(["Scenario", "Tokens/sec", "Approx TTFT", "Avg Latency", "P95 Latency", "Req/sec", "Failures"])
        
        # WARMUP
        print("\n--- Running Warmup ---")
        async with aiohttp.ClientSession() as session:
            for i in range(3):
                print(f"Warmup {i+1}/3...")
                await fetch(session, {"prompt": "warmup test single token", "type": "warmup"})
        print("Warmup complete.")
        
        # Static Benchmarks
        res, ttime = await run_batch(short_prompt, concurrency=1, total_requests=50)
        print_and_save_stats(res, 1, ttime, "Single Thread (Short)", csv_writer, raw_logs)
        
        res, ttime = await run_batch(short_prompt, concurrency=5, total_requests=50)
        print_and_save_stats(res, 5, ttime, "5 Concurrent (Short)", csv_writer, raw_logs)

        res, ttime = await run_batch(medium_prompt, concurrency=5, total_requests=50)
        print_and_save_stats(res, 5, ttime, "5 Concurrent (Medium)", csv_writer, raw_logs)
        
        res, ttime = await run_batch(long_prompt, concurrency=1, total_requests=50)
        print_and_save_stats(res, 1, ttime, "Single Thread (Long)", csv_writer, raw_logs)

        res, ttime = await run_batch(long_prompt, concurrency=5, total_requests=50)
        print_and_save_stats(res, 5, ttime, "5 Concurrent (Long)", csv_writer, raw_logs)
        
        # Dynamic Load Scaling Test
        await run_scaling_test(short_prompt, csv_writer, raw_logs)

    with open("results/raw_logs.json", "w") as f:
        json.dump(raw_logs, f, indent=2)
        
    print("\nBenchmark complete! Results saved to results/benchmark.csv and results/raw_logs.json")

if __name__ == "__main__":
    asyncio.run(main())
