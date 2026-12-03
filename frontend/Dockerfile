FROM nginx:alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html /usr/share/nginx/html/index.html
COPY css /usr/share/nginx/html/css
COPY js /usr/share/nginx/html/js
COPY pages /usr/share/nginx/html/pages
COPY assets /usr/share/nginx/html/assets

# Cache busting: Cloudflare can keep JS/CSS in browsers for hours, and ES module imports
# carry no version. Load the app from /v/<build>/js/... instead: every relative import then
# gets the same unique prefix, and nginx strips it again (see nginx.conf). Re-runs whenever
# any file above changes, so each deploy gets a new prefix.
RUN BUILD=$(date +%Y%m%d%H%M%S) \
    && sed -i -E "s#src=\"js/boot\.js[^\"]*\"#src=\"v/${BUILD}/js/boot.js\"#; s#href=\"css/style\.css[^\"]*\"#href=\"v/${BUILD}/css/style.css\"#" /usr/share/nginx/html/index.html \
    && grep -q "v/${BUILD}/js/boot.js" /usr/share/nginx/html/index.html

EXPOSE 80
