from huggingface_hub import scan_cache_dir, delete_repo_cache

# Scan Hugging Face cache
cache_info = scan_cache_dir()
print(f"Cache directory: {cache_info.cache_dir}\n")

# Loop through all cached repos
for repo in cache_info.repos:
    # Whisper models usually start with 'openai/whisper'
    if "openai/whisper" in repo.repo_id.lower():
        delete_repo_cache(repo)
        print(f"Deleted Whisper model: {repo.repo_id}")

print("✅ All Whisper models removed.")
