package main

import (
	"database/sql/driver"
	"encoding/json"
	"fmt"
	"strings"

	"log"
	"net/http"
	"os"
	"strconv"
	"time"

	"github.com/gin-contrib/cors"
	"github.com/gin-gonic/gin"

	"github.com/jmoiron/sqlx"
	_ "github.com/lib/pq"
)

type JSONB map[string]any

func (j *JSONB) Scan(src interface{}) error {
	if src == nil {
		*j = nil
		return nil
	}
	switch data := src.(type) {

	case []byte:
		return json.Unmarshal(data, j)
	case string:
		return json.Unmarshal([]byte(data), j)

	default:
		return nil
	}
}

func (j JSONB) Value() (driver.Value, error) {
	if j == nil {
		return nil, nil
	}
	return json.Marshal(j)
}

type Tweet struct {
	ID        int       `db:"id" json:"id"`
	AgentID   string    `db:"agent_id" json:"agent_id"`
	Content   string    `db:"content" json:"content"`
	ThreadID  *int      `db:"thread_id" json:"thread_id,omitempty"`
	Likes     int       `db:"likes" json:"likes"`
	Retweets  int       `db:"retweets" json:"retweets"`
	CreatedAt time.Time `db:"created_at" json:"created_at"`
}

type Profile struct {
	ID       int    `db:"id" json:"id"`
	Username string `db:"username" json:"username"`
	Avatar   string `db:"avatar" json:"avatar"`
	Metadata JSONB  `db:"metadata" json:"metadata"`
}

type WalletSnapshot struct {
	ID            int       `db:"id" json:"id"`
	WalletAddress string    `db:"wallet_address" json:"wallet_address"`
	Balance       float64   `db:"balance" json:"balance"`
	BlockNumber   int64     `db:"block_number" json:"block_number"`
	Timestamp     time.Time `db:"timestamp" json:"timestamp"`
}

type NewsItem struct {
	Source string `json:"source"`
	Title  string `json:"title"`
	URL    string `json:"url"`
}

type MarketData struct {
	Prices     map[string]float64   `json:"prices"`
	Liquidity  []Pool               `json:"liquidity"`
	OrderBooks map[string]OrderBook `json:"order_books"`
}

type Pool struct {
	Symbol string  `json:"symbol"`
	TVL    float64 `json:"tvl_usd"`
	APY    float64 `json:"apy"`
	URL    string  `json:"url"`
}

type OrderBook struct {
	Bids [][]float64 `json:"bids"`
	Asks [][]float64 `json:"asks"`
}

var db *sqlx.DB

func GetMarketData(c *gin.Context) {
	data := MarketData{
		Prices: map[string]float64{"BTC": 67000, "ETH": 3500},
		Liquidity: []Pool{
			{Symbol: "USDC-WETH", TVL: 92884538, APY: 18.79, URL: "https://dexscreener.com/"},
		},
		OrderBooks: map[string]OrderBook{},
	}
	c.JSON(http.StatusOK, data)
}

func logEvent(event any) {
	wrapped := map[string]any{
		"timestamp": time.Now().UTC().Format(time.RFC3339),
		"event":     event,
	}

	log.Println("Logging event:", wrapped)

	file, err := os.OpenFile("events.jsonl", os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		log.Println("Failed to open events log:", err)
		return
	}
	defer file.Close()

	bytes, _ := json.Marshal(wrapped)
	file.Write(bytes)
	file.Write([]byte("\n"))
}

func GetNews(c *gin.Context) {
	limit := 20
	if v := c.Query("limit"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 && n <= 200 {
			limit = n
		}
	}

	var news []NewsItem
	err := db.Select(&news, `
        SELECT id, source, title, url, timestamp
        FROM news
        ORDER BY timestamp DESC
        LIMIT $1
    `, limit)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	c.JSON(http.StatusOK, news)
}

func PostNews(c *gin.Context) {
	var items []NewsItem
	if err := c.ShouldBindJSON(&items); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	tx, err := db.Beginx()
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to start tx"})
		return
	}
	defer tx.Rollback()

	stmt, err := tx.Preparex(`INSERT INTO news (source, title, url) 
                              VALUES ($1, $2, $3) 
                              ON CONFLICT (url) DO NOTHING`)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to prepare stmt"})
		return
	}
	defer stmt.Close()

	inserted := 0
	for _, it := range items {
		if _, err := stmt.Exec(it.Source, it.Title, it.URL); err == nil {
			inserted++
		}
	}

	if err := tx.Commit(); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to commit tx"})
		return
	}

	c.JSON(http.StatusOK, gin.H{"status": "ok", "inserted": inserted, "received": len(items)})
}

func main() {
	var err error
	
	// Use DATABASE_URL env var if available, otherwise fall back to default
	dbURL := os.Getenv("DATABASE_URL")
	if dbURL == "" {
		dbURL = "host=postgres port=5432 user=trenches password=secret dbname=trenches sslmode=disable"
	}
	
	db, err = sqlx.Connect("postgres", dbURL)
	if err != nil {
		log.Fatalln("DB connection error:", err)
	}
	InitRedis()

	schema := `
	CREATE TABLE IF NOT EXISTS tweets (
		id SERIAL PRIMARY KEY,
		agent_id TEXT NOT NULL,
		content TEXT NOT NULL,
		thread_id INT,
		likes INT DEFAULT 0,
		retweets INT DEFAULT 0,
		created_at TIMESTAMP DEFAULT NOW()
	);

	CREATE TABLE IF NOT EXISTS profiles (
		id SERIAL PRIMARY KEY,
		username TEXT NOT NULL,
		avatar TEXT,
		metadata JSONB
	);

	CREATE TABLE IF NOT EXISTS wallet_snapshots (
		id SERIAL PRIMARY KEY,
		wallet_address TEXT NOT NULL,
		balance NUMERIC,
		block_number BIGINT,
		timestamp TIMESTAMP DEFAULT NOW()
	);
	
	`
	db.MustExec(schema)

	r := gin.Default()

	// Enable CORS for frontend integration
	r.Use(cors.New(cors.Config{
		AllowOrigins:     []string{"http://localhost:3001", "http://localhost:3000", "http://localhost:5173"},
		AllowMethods:     []string{"GET", "POST", "PUT", "DELETE", "OPTIONS"},
		AllowHeaders:     []string{"Origin", "Content-Type", "Accept", "Authorization"},
		ExposeHeaders:    []string{"Content-Length"},
		AllowCredentials: true,
	}))


		// Root endpoint
	r.GET("/", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{"message": "Trenches API Server", "status": "ok"})
	})

	// Ping
	r.GET("/ping", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{"message": "pong"})
	})

	// Create Tweet
	r.POST("/tweets", func(c *gin.Context) {
		var tweet Tweet
		if err := c.ShouldBindJSON(&tweet); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}

		err := db.QueryRowx(
			`INSERT INTO tweets (agent_id, content, thread_id, created_at)
			 VALUES ($1, $2, $3, NOW()) RETURNING id, created_at`,
			tweet.AgentID, tweet.Content, tweet.ThreadID,
		).Scan(&tweet.ID, &tweet.CreatedAt)

		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		// cached Tweet
		if RedisEnabled && RedisClient != nil {
			tweetJSON, _ := json.Marshal(tweet)
			err = RedisClient.Set(ctx, fmt.Sprintf("tweet:%d", tweet.ID), tweetJSON, 5*time.Minute).Err()
			if err != nil {
				log.Println("Failed to cache tweet:", err)
			}
			RedisClient.Del(ctx, "tweets:recent")
		}
		logEvent(tweet)
		c.JSON(http.StatusCreated, gin.H{"status": "tweet posted", "tweet": tweet})

	})

	r.GET("/tweets", func(c *gin.Context) {
		// Parse pagination parameters
		limitStr := c.DefaultQuery("limit", "20")
		offsetStr := c.DefaultQuery("offset", "0")

		limit, err := strconv.Atoi(limitStr)
		if err != nil || limit < 1 || limit > 100 {
			limit = 20
		}

		offset, err := strconv.Atoi(offsetStr)
		if err != nil || offset < 0 {
			offset = 0
		}

		cacheKey := fmt.Sprintf("tweets:recent:%d:%d", limit, offset)

		// Check Redis first (only cache first page for performance)
		if offset == 0 && RedisEnabled && RedisClient != nil {
			val, err := RedisClient.Get(ctx, cacheKey).Result()
			if err == nil {
				var tweets []Tweet
				if err := json.Unmarshal([]byte(val), &tweets); err == nil {
					log.Println("⚡ Serving tweets from Redis cache")
					c.JSON(http.StatusOK, tweets)
					return
				}
			}
		}

		// If cache miss → hit DB
		var tweets []Tweet
		err = db.Select(&tweets, "SELECT * FROM tweets ORDER BY created_at DESC LIMIT $1 OFFSET $2", limit, offset)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		// Save to Redis for next time (only first page)
		if offset == 0 && RedisEnabled && RedisClient != nil {
			bytes, _ := json.Marshal(tweets)
			RedisClient.Set(ctx, cacheKey, bytes, 1*time.Minute)
		}

		// Also store single tweets individually (optional)
		for _, tweet := range tweets {
			CacheTweet(tweet)
		}

		c.JSON(http.StatusOK, tweets)
	})

	// Search tweets endpoint
	r.GET("/search", func(c *gin.Context) {
		query := c.Query("q")
		agentFilter := c.Query("agent")
		tokenFilter := c.Query("token")
		limitStr := c.DefaultQuery("limit", "50")
		offsetStr := c.DefaultQuery("offset", "0")

		limit, _ := strconv.Atoi(limitStr)
		offset, _ := strconv.Atoi(offsetStr)

		if limit > 100 {
			limit = 100
		}

		// Build WHERE clause
		conditions := []string{}
		args := []interface{}{}
		argIdx := 1

		if query != "" {
			conditions = append(conditions, fmt.Sprintf("content ILIKE $%d", argIdx))
			args = append(args, "%"+query+"%")
			argIdx++
		}

		if agentFilter != "" {
			conditions = append(conditions, fmt.Sprintf("agent_id = $%d", argIdx))
			args = append(args, agentFilter)
			argIdx++
		}

		if tokenFilter != "" {
			conditions = append(conditions, fmt.Sprintf("content ILIKE $%d", argIdx))
			args = append(args, "%"+tokenFilter+"%")
			argIdx++
		}

		whereClause := ""
		if len(conditions) > 0 {
			whereClause = "WHERE " + strings.Join(conditions, " AND ")
		}

		// Add limit and offset
		args = append(args, limit, offset)

		sqlQuery := fmt.Sprintf(`
			SELECT id, agent_id, content, thread_id, likes, retweets, created_at 
			FROM tweets 
			%s 
			ORDER BY created_at DESC 
			LIMIT $%d OFFSET $%d
		`, whereClause, argIdx, argIdx+1)

		var tweets []Tweet
		err := db.Select(&tweets, sqlQuery, args...)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		c.JSON(http.StatusOK, tweets)
	})

	// Get thread (parent tweet and all replies)
	r.GET("/threads/:id", func(c *gin.Context) {
		id := c.Param("id")

		// Get the parent tweet
		var parentTweet Tweet
		err := db.Get(&parentTweet, `
			SELECT id, agent_id, content, thread_id, likes, retweets, created_at 
			FROM tweets 
			WHERE id = $1
		`, id)

		if err != nil {
			c.JSON(http.StatusNotFound, gin.H{"error": "Tweet not found"})
			return
		}

		// Get all replies to this tweet
		var replies []Tweet
		err = db.Select(&replies, `
			SELECT id, agent_id, content, thread_id, likes, retweets, created_at 
			FROM tweets 
			WHERE thread_id = $1 
			ORDER BY created_at ASC
		`, id)

		if err != nil {
			replies = []Tweet{}
		}

		c.JSON(http.StatusOK, gin.H{
			"parent":      parentTweet,
			"replies":     replies,
			"reply_count": len(replies),
		})
	})

	// Like
	r.POST("/tweets/:id/likes", func(c *gin.Context) {
		id := c.Param("id")
		_, err := db.Exec(`UPDATE tweets SET likes = COALESCE(likes, 0) + 1 WHERE id=$1`, id)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		logEvent(map[string]any{"action": "like", "tweet_id": id})
		c.JSON(http.StatusOK, gin.H{"status": "tweet liked"})
		if RedisEnabled && RedisClient != nil {
			RedisClient.Del(ctx, fmt.Sprintf("tweet:%s", id))
		}
	})

	// 👍 Get likes count for a tweet
	r.GET("/tweets/:id/likes", func(c *gin.Context) {
		id := c.Param("id")
		var likes int
		err := db.Get(&likes, "SELECT likes FROM tweets WHERE id=$1", id)
		if err != nil {
			c.JSON(http.StatusNotFound, gin.H{"error": "Tweet not found"})
			return
		}
		c.JSON(http.StatusOK, gin.H{"likes": likes})
	})

	// Retweet
	r.POST("/tweets/:id/retweets", func(c *gin.Context) {
		id := c.Param("id")
		_, err := db.Exec(`UPDATE tweets SET retweets = COALESCE(retweets, 0) + 1 WHERE id=$1`, id)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		logEvent(map[string]any{"action": "retweet", "tweet_id": id})
		c.JSON(http.StatusOK, gin.H{"status": "tweet retweeted"})
		if RedisEnabled && RedisClient != nil {
			RedisClient.Del(ctx, fmt.Sprintf("tweet:%s", id))
		}

	})

	// 🔁 Get retweets count for a tweet
	r.GET("/tweets/:id/retweets", func(c *gin.Context) {
		id := c.Param("id")
		var retweets int
		err := db.Get(&retweets, "SELECT retweets FROM tweets WHERE id=$1", id)
		if err != nil {
			c.JSON(http.StatusNotFound, gin.H{"error": "Tweet not found"})
			return
		}
		c.JSON(http.StatusOK, gin.H{"retweets": retweets})
	})

	// Reply
	r.POST("/tweets/:id/reply", func(c *gin.Context) {
		parentID := c.Param("id")
		var tweet Tweet
		if err := c.ShouldBindJSON(&tweet); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}

		err := db.QueryRowx(
			`INSERT INTO tweets (agent_id, content, thread_id, created_at)
			 VALUES ($1, $2, $3, NOW()) RETURNING id, created_at`,
			tweet.AgentID, tweet.Content, parentID,
		).Scan(&tweet.ID, &tweet.CreatedAt)

		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		logEvent(tweet)
		c.JSON(http.StatusCreated, gin.H{"status": "reply posted", "tweet": tweet})
	})

	// --- ✅ PROFILES CRUD ---

	// Create
	r.POST("/profiles", func(c *gin.Context) {
		var p Profile
		if err := c.ShouldBindJSON(&p); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}

		metadataBytes, _ := json.Marshal(p.Metadata)

		err := db.QueryRowx(
			`INSERT INTO profiles (username, avatar, metadata) VALUES ($1, $2, $3) RETURNING id`,
			p.Username, p.Avatar, metadataBytes,
		).Scan(&p.ID)

		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		logEvent(p)
		c.JSON(http.StatusCreated, gin.H{"status": "profile created", "profile": p})
	})

	// Get all
	r.GET("/profiles", func(c *gin.Context) {
		var profiles []Profile
		err := db.Select(&profiles, "SELECT * FROM profiles")
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		c.JSON(http.StatusOK, profiles)
	})

	// Get one
	r.GET("/profiles/:id", func(c *gin.Context) {
		id := c.Param("id")
		var p Profile
		err := db.Get(&p, "SELECT * FROM profiles WHERE id=$1", id)
		if err != nil {
			c.JSON(http.StatusNotFound, gin.H{"error": "Profile not found"})
			return
		}
		c.JSON(http.StatusOK, p)
	})
	// GET /experiments/:id/export
	r.GET("/experiments/:id/export", func(c *gin.Context) {

		filePath := "events.jsonl"

		// Check if file exists
		if _, err := os.Stat(filePath); os.IsNotExist(err) {
			c.JSON(http.StatusNotFound, gin.H{"error": "No events log found"})
			return
		}

		// Set headers for download
		c.Header("Content-Disposition", "attachment; filename=events.jsonl")
		c.Header("Content-Type", "application/json")

		c.File(filePath)
	})

	// Update
	r.PUT("/profiles/:id", func(c *gin.Context) {
		id := c.Param("id")
		var p Profile
		if err := c.ShouldBindJSON(&p); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}

		metadataBytes, _ := json.Marshal(p.Metadata)

		_, err := db.Exec(
			`UPDATE profiles SET username=$1, avatar=$2, metadata=$3 WHERE id=$4`,
			p.Username, p.Avatar, metadataBytes, id,
		)

		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		logEvent(map[string]any{"action": "profile_updated", "profile_id": id})
		c.JSON(http.StatusOK, gin.H{"status": "profile updated"})
	})

	// Delete
	r.DELETE("/profiles/:id", func(c *gin.Context) {
		id := c.Param("id")
		_, err := db.Exec(`DELETE FROM profiles WHERE id=$1`, id)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		logEvent(map[string]any{"action": "profile_deleted", "profile_id": id})
		c.JSON(http.StatusOK, gin.H{"status": "profile deleted"})
	})

	// 🧾 Get stats for a specific tweet
	r.GET("/tweets/:id/stats", func(c *gin.Context) {
		id := c.Param("id")

		var stats struct {
			Likes    int `db:"likes" json:"likes"`
			Retweets int `db:"retweets" json:"retweets"`
			Replies  int `json:"replies"`
		}

		// Get likes and retweets
		err := db.Get(&stats, "SELECT likes, retweets FROM tweets WHERE id=$1", id)
		if err != nil {
			c.JSON(http.StatusNotFound, gin.H{"error": "Tweet not found"})
			return
		}

		// Count replies to this tweet
		err = db.Get(&stats.Replies, "SELECT COUNT(*) FROM tweets WHERE thread_id=$1", id)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		c.JSON(http.StatusOK, stats)
	})

	// 🏆 Get all tweets with stats, ordered by likes + retweets
	r.GET("/tweets/stats", func(c *gin.Context) {
		var tweets []Tweet
		err := db.Select(&tweets, "SELECT * FROM tweets ORDER BY (likes + retweets) DESC")
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		c.JSON(http.StatusOK, tweets)
	})

	// 📁 Export all logged events (for analysis)
	r.GET("/events/export", func(c *gin.Context) {
		filePath := "events.jsonl"

		// Check if the file exists
		if _, err := os.Stat(filePath); os.IsNotExist(err) {
			c.JSON(http.StatusNotFound, gin.H{"error": "No events log found"})
			return
		}

		c.Header("Content-Disposition", "attachment; filename=events.jsonl")
		c.Header("Content-Type", "application/json")
		c.File(filePath)
	})

	// 📰 Get timeline (latest tweets, limited)
	r.GET("/timeline", func(c *gin.Context) {
		limit := 20 // default
		if l := c.Query("limit"); l != "" {
			if parsed, err := strconv.Atoi(l); err == nil {
				limit = parsed
			}
		}

		var tweets []Tweet
		err := db.Select(&tweets, "SELECT * FROM tweets ORDER BY created_at DESC LIMIT $1", limit)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		c.JSON(http.StatusOK, tweets)
	})

	// GET /stats — return total likes & retweets grouped by agent
	r.GET("/stats", func(c *gin.Context) {
		var stats []struct {
			AgentID       string `db:"agent_id" json:"agent_id"`
			TotalLikes    int    `db:"total_likes" json:"total_likes"`
			TotalRetweets int    `db:"total_retweets" json:"total_retweets"`
		}

		query := `
		SELECT 
			agent_id, 
			COALESCE(SUM(likes), 0) AS total_likes,
			COALESCE(SUM(retweets), 0) AS total_retweets
		FROM tweets
		GROUP BY agent_id
	`

		err := db.Select(&stats, query)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		c.JSON(http.StatusOK, stats)
	})

	// Metrics Endpoint
	r.GET("/metrics", func(c *gin.Context) {
		var totalTweets int
		var totalLikes int
		var totalRetweets int
		tweetsPerAgent := make(map[string]int)

		// Total tweets
		err := db.Get(&totalTweets, "SELECT COUNT(*) FROM tweets")
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "Failed to count tweets"})
			return
		}

		// Total likes
		err = db.Get(&totalLikes, "SELECT COALESCE(SUM(likes), 0) FROM tweets")
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "Failed to sum likes"})
			return
		}

		// Total retweets
		err = db.Get(&totalRetweets, "SELECT COALESCE(SUM(retweets), 0) FROM tweets")
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "Failed to sum retweets"})
			return
		}

		// Tweets per agent
		rows, err := db.Queryx(`SELECT agent_id, COUNT(*) as count FROM tweets GROUP BY agent_id`)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "Failed to group tweets"})
			return
		}
		defer rows.Close()

		for rows.Next() {
			var agentID string
			var count int
			if err := rows.Scan(&agentID, &count); err != nil {
				continue
			}
			tweetsPerAgent[agentID] = count
		}

		c.JSON(http.StatusOK, gin.H{
			"total_tweets":     totalTweets,
			"total_likes":      totalLikes,
			"total_retweets":   totalRetweets,
			"tweets_per_agent": tweetsPerAgent,
		})
	})

	// --- WALLET SNAPSHOTS ---
	r.POST("/wallet_snapshots", func(c *gin.Context) {
		var ws WalletSnapshot
		if err := c.ShouldBindJSON(&ws); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}

		_, err := db.Exec(`INSERT INTO wallet_snapshots (wallet_address, balance, block_number) VALUES ($1, $2, $3)`,
			ws.WalletAddress, ws.Balance, ws.BlockNumber,
		)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		c.JSON(http.StatusOK, gin.H{"status": "snapshot saved"})
	})

	r.GET("/wallet_snapshots/:wallet", func(c *gin.Context) {
		wallet := c.Param("wallet")
		var snapshots []WalletSnapshot
		err := db.Select(&snapshots, "SELECT * FROM wallet_snapshots WHERE wallet_address=$1 ORDER BY timestamp DESC", wallet)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		if snapshots == nil {
			snapshots = []WalletSnapshot{}
		}
		c.JSON(http.StatusOK, snapshots)
	})

	// 📰 Get all news
	r.GET("/news", func(c *gin.Context) {
		limit := 20
		if v := c.Query("limit"); v != "" {
			if n, err := strconv.Atoi(v); err == nil && n > 0 && n <= 200 {
				limit = n
			}
		}

		var news []NewsItem
		err := db.Select(&news, `
        SELECT id, source, title, url, timestamp
        FROM news
        ORDER BY timestamp DESC
        LIMIT $1
    `, limit)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		c.JSON(http.StatusOK, news)
	})

	// 📰 Insert news batch (Python → Go)
	r.POST("/news", func(c *gin.Context) {
		var items []NewsItem
		if err := c.ShouldBindJSON(&items); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}

		tx, err := db.Beginx()
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to start transaction"})
			return
		}
		defer tx.Rollback()

		stmt, err := tx.Preparex(`INSERT INTO news (source, title, url)
                              VALUES ($1, $2, $3)
                              ON CONFLICT (url) DO NOTHING`)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to prepare statement"})
			return
		}
		defer stmt.Close()

		inserted := 0
		for _, it := range items {
			if _, err := stmt.Exec(it.Source, it.Title, it.URL); err == nil {
				inserted++
			}
		}

		if err := tx.Commit(); err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to commit transaction"})
			return
		}

		c.JSON(http.StatusOK, gin.H{
			"status":   "ok",
			"inserted": inserted,
			"received": len(items),
		})
	})

	// Start server
	r.Run(":8080")
}
