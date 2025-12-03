# Use official Golang base image
FROM golang:1.23

# Force cache invalidation - v2
ARG CACHEBUST=1

# Set working directory inside container
WORKDIR /app

# Copy Go module files from backend folder
COPY backend/go.mod ./
COPY backend/go.sum* ./

# Download dependencies
RUN go mod download

# Copy the rest of backend code
COPY backend/ .

# Build the Go app (produces 'app' binary)
RUN CGO_ENABLED=0 go build -o app 

# Expose the port your app listens on
EXPOSE 8080

# Run the binary
CMD ["./app"]
