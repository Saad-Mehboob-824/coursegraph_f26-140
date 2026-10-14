# YouTube Data API replies for tests

Hand-made in the shape the YouTube Data API v3 documents for `playlists.list`,
`playlistItems.list` (two pages) and `videos.list`. `deletedVid3` is in the playlist but
missing from `videos.list`, the way a deleted or private video is. `videos.list`
returns items out of playlist order on purpose.
