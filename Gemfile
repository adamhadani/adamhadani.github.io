source "https://rubygems.org"

# Pages supplies Jekyll, the theme dependencies and the plugins in _config.yml.
gem "github-pages", "~> 232", group: :jekyll_plugins

# Keep the Mac preview workarounds out of the Linux Pages dependency check.
# https://github.com/ruby/openssl/issues/949
if RUBY_PLATFORM.include?("darwin")
  gem "openssl", ">= 3.3.1"
  gem "faraday-retry"
end

# Windows and JRuby does not include zoneinfo files, so bundle the tzinfo-data gem
# and associated library.
platforms :mingw, :x64_mingw, :mswin, :jruby do
  gem "tzinfo", ">= 1", "< 3"
  gem "tzinfo-data"
end

# Performance-booster for watching directories on Windows
gem "wdm", "~> 0.1", :platforms => [:mingw, :x64_mingw, :mswin]

# Lock `http_parser.rb` gem to `v0.6.x` on JRuby builds since newer versions of the gem
# do not have a Java counterpart.
gem "http_parser.rb", "~> 0.6.0", :platforms => [:jruby]
