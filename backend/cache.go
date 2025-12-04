package main

import (
	"context"
	"encoding/json"
	"log"
	"os"
	"time"

	"github.com/redis/go-redis/v9"
)

var ctx = context.Background()

// RedisClient holds the global Redis connection
var RedisClient *redis.Client

// RedisEnabled indicates if Redis is available
var RedisEnabled = false

// InitRedis initializes the Redis connection (optional - app works without it)
func InitRedis() {
	// Check for REDIS_URL environment variable first (Railway/production)
	redisURL := os.Getenv("REDIS_URL")
	
	var opts *redis.Options
	var err error
	
	if redisURL != "" {
		opts, err = redis.ParseURL(redisURL)
		if err != nil {
			log.Printf("⚠️ Failed to parse REDIS_URL: %v - Redis caching disabled", err)
			return
		}
	} else {
		// Default to local Redis
		opts = &redis.Options{
			Addr:     "redis:6379",
			Password: "",
			DB:       0,
		}
	}
	
	RedisClient = redis.NewClient(opts)

	// Test connection
	_, err = RedisClient.Ping(ctx).Result()
	if err != nil {
		log.Printf("⚠️ Redis connection failed: %v - Redis caching disabled", err)
		RedisClient = nil
		return
	}
	
	RedisEnabled = true
	log.Println("✅ Connected to Redis")
}

// CacheTweet stores a tweet in Redis with a short expiry
func CacheTweet(tweet Tweet) {
	if !RedisEnabled || RedisClient == nil {
		return
	}
	
	data, err := json.Marshal(tweet)
	if err != nil {
		log.Printf("❌ Failed to marshal tweet: %v", err)
		return
	}

	key := "tweet:" + string(rune(tweet.ID))
	err = RedisClient.Set(ctx, key, data, 5*time.Minute).Err()
	if err != nil {
		log.Printf("❌ Failed to cache tweet: %v", err)
		return
	}

	log.Printf("🗃️ Cached tweet: %d", tweet.ID)
}

// GetCachedTweet tries to get a tweet from cache first
func GetCachedTweet(id string) (*Tweet, error) {
	if !RedisEnabled || RedisClient == nil {
		return nil, nil
	}
	
	val, err := RedisClient.Get(ctx, "tweet:"+id).Result()
	if err == redis.Nil {
		// Cache miss
		return nil, nil
	} else if err != nil {
		return nil, err
	}

	var tweet Tweet
	if err := json.Unmarshal([]byte(val), &tweet); err != nil {
		return nil, err
	}

	log.Printf("⚡ Cache hit: %d", tweet.ID)
	return &tweet, nil
}
