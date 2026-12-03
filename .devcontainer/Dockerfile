FROM ruby:3.2-slim

RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends build-essential git libssl-dev \
    && rm -rf /var/lib/apt/lists/*

RUN gem install --no-document github-pages webrick bundler

WORKDIR /srv/jekyll