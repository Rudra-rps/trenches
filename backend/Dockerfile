# Use official Golang base image
FROM golang:1.23

# Set working directory inside container
WORKDIR /app

# Copy Go module files
COPY go.mod ./
COPY go.sum* ./

# Download dependencies (generates go.sum if missing)
RUN go mod download || go mod tidy

# Copy the rest of your code
COPY . .

# Tidy up dependencies to ensure go.sum is correct
RUN go mod tidy

# Build the Go app (produces 'app' binary)
RUN go build -o app 

# Expose the port your app listens on
EXPOSE 8080

# Run the binary
CMD ["./app"]
