// Package rng derives independent random streams from a run seed, so that
// adding a random draw in one place cannot shift draws made anywhere else.
package rng

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/rand/v2"
)

// Stream returns the generator for one purpose, item (usually a round) and agent.
func Stream(seed int64, purpose string, item, agent int) *rand.Rand {
	sum := sha256.Sum256(fmt.Appendf(nil, "%d|%s|%d|%d", seed, purpose, item, agent))
	return rand.New(rand.NewPCG(
		binary.LittleEndian.Uint64(sum[0:8]),
		binary.LittleEndian.Uint64(sum[8:16]),
	))
}
