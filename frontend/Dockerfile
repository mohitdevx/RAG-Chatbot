FROM node:20-alpine

WORKDIR /app

# Copy package lists and install dependencies
COPY package.json package-lock.json* ./
RUN npm install

# Copy source code
COPY . .

# Expose Vite default port
EXPOSE 5173

# Run Vite dev server in host-bound mode for Docker
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
